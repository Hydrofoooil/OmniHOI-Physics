#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <mujoco/mujoco.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <vector>
namespace py = pybind11;
template <class T> using A = py::array_t<T, py::array::c_style | py::array::forcecast>;
using V = std::array<double, 3>;
py::tuple check(py::object model, py::object data, A<double> motion, A<int> actuators, A<int> objects,
                A<int> hands, A<int> props, A<int> digits, A<double> plane, A<double> hulls, A<double> verts,
                int primary, A<int> roots, bool record) {
    if (!py::isinstance(model, py::module_::import("mujoco").attr("MjModel")) ||
        !py::isinstance(data, py::module_::import("mujoco").attr("MjData")) ||
        data.attr("model").ptr() != model.ptr())
        throw std::invalid_argument("Unexpected MuJoCo model or data");
    auto *m = reinterpret_cast<const mjModel *>(model.attr("_address").cast<uintptr_t>());
    auto *d = reinterpret_cast<mjData *>(data.attr("_address").cast<uintptr_t>());
    if (!m || !d || mj_version() != mjVERSION_HEADER)
        throw std::runtime_error("invalid MuJoCo build");
    if (motion.ndim() != 3 || actuators.ndim() != 2 || objects.ndim() != 1 || hands.ndim() != 1 ||
        props.ndim() != 1 || digits.ndim() != 1 || hulls.ndim() != 2 || verts.ndim() != 2 ||
        plane.ndim() != 1)
        throw std::invalid_argument("Invalid execution array rank");
    const int N = motion.shape(0), H = motion.shape(1), C = motion.shape(2) - 7, O = objects.size();
    if (N <= 0 || H != m->nmocap || H < 1 || H > 2 || C * H != m->nu || actuators.size() != m->nu ||
        hands.size() != m->ngeom || props.size() != m->ngeom || digits.size() != m->ngeom || O < 1 ||
        plane.size() != 4 || hulls.shape(1) != 5 || verts.shape(1) != 3)
        throw std::invalid_argument("Invalid hand layout");
    auto c = motion.unchecked<3>();
    if (roots.ndim() != 1 || roots.size() != H)
        throw std::invalid_argument("Invalid hand roots");
    auto rt = roots.unchecked<1>();
    for (int h = 0; h < H; ++h)
        if (rt(h) < 0 || rt(h) >= m->nbody)
            throw std::invalid_argument("Invalid hand root");
    auto ob = objects.unchecked<1>();
    auto ha = hands.unchecked<1>();
    auto oo = props.unchecked<1>();
    auto pad = digits.unchecked<1>();
    auto act = actuators.unchecked<2>();
    auto pl = plane.unchecked<1>();
    auto hu = hulls.unchecked<2>();
    auto v = verts.unchecked<2>();
    if (act.shape(0) != H || act.shape(1) != C)
        throw std::invalid_argument("bad channels");
    for (int g = 0; g < m->ngeom; ++g)
        if (ha(g) >= H || oo(g) >= O || (ha(g) >= 0 && (pad(g) < 0 || pad(g) > 5)))
            throw std::invalid_argument("bad contact group");
    for (int o = 0; o < O; ++o)
        if (ob(o) < 0 || ob(o) >= m->nbody)
            throw std::invalid_argument("bad rigid body");
    for (int h = 0; h < H; ++h) {
        for (int j = 0; j < C; ++j)
            if (act(h, j) < 0 || act(h, j) >= m->nu)
                throw std::invalid_argument("bad actuator");
    }
    for (int i = 0; i < hulls.shape(0); ++i)
        if (!std::isfinite(hu(i, 0) + hu(i, 1) + hu(i, 2) + hu(i, 3)) || hu(i, 0) < 0 || hu(i, 0) >= H ||
            hu(i, 1) < 0 || hu(i, 1) >= m->nbody || hu(i, 2) < 0 || hu(i, 2) > hu(i, 3) ||
            hu(i, 3) > verts.shape(0))
            throw std::invalid_argument("bad hull");
    if (primary < 0 || primary >= O)
        throw std::invalid_argument("Invalid primary object");
    A<double> orientation({record ? 0 : N, O, 4});
    auto rotations = orientation.mutable_unchecked<3>();
    A<double> position({N, O, 3}), center({N, O, 3}), velocity({N, O, 3});
    A<double> load({N, O}), support({N, O}), opposition({N, O});
    A<double> floor({N, H}), hand_load({N, H}), grip({N, H}), interaction({N, 2});
    for (auto *array : {&load, &support, &opposition, &floor, &hand_load, &grip, &interaction})
        std::fill_n(array->mutable_data(), array->size(), 0.);
    auto positions = position.mutable_unchecked<3>();
    auto centers = center.mutable_unchecked<3>();
    auto velocities = velocity.mutable_unchecked<3>();
    auto normal = load.mutable_unchecked<2>();
    auto scene = support.mutable_unchecked<2>();
    auto opposed = opposition.mutable_unchecked<2>();
    auto depth = floor.mutable_unchecked<2>();
    auto hand = hand_load.mutable_unchecked<2>();
    auto primary_grip = grip.mutable_unchecked<2>();
    auto pair = interaction.mutable_unchecked<2>();
    A<double> bodies({record ? N : 0, O, 22}), wrists({record ? N : 0, H, 11});
    std::fill_n(bodies.mutable_data(), bodies.size(), 0.);
    std::fill_n(wrists.mutable_data(), wrists.size(), 0.);
    auto body = bodies.mutable_unchecked<3>();
    auto wrist = wrists.mutable_unchecked<3>();
    std::vector<V> forces(6 * H * O);
    {
        py::gil_scoped_release release;
        const double start = d->time > 0 ? d->time + m->opt.timestep : 0.0;
        for (int t = 0; t < N; ++t) {
            for (int h = 0; h < H; ++h) {
                mju_copy3(d->mocap_pos + 3 * h, &c(t, h, 0));
                mju_copy4(d->mocap_quat + 4 * h, &c(t, h, 3));
                for (int j = 0; j < C; ++j) {
                    int a = act(h, j);
                    const double x = c(t, h, j + 7);
                    d->ctrl[a] = m->actuator_ctrllimited[a] ? std::clamp(x, m->actuator_ctrlrange[2 * a],
                                                                         m->actuator_ctrlrange[2 * a + 1])
                                                            : x;
                }
            }
            if (t || start > 0.0)
                mj_step(m, d);
            else
                mj_forward(m, d);
            if (!std::isfinite(d->time) || std::abs(d->time - (start + m->opt.timestep * t)) > 1.e-7)
                throw std::runtime_error("clock diverged");
            std::fill(forces.begin(), forces.end(), V{});
            for (int o = 0; o < O; ++o) {
                const int b = ob(o);
                if (!record)
                    mju_copy4(&rotations(t, o, 0), d->xquat + 4 * b);
                mju_copy3(&positions(t, o, 0), d->xpos + 3 * b);
                mju_copy3(&centers(t, o, 0), d->xipos + 3 * b);
                mjtNum vel[6];
                mj_objectVelocity(m, d, mjOBJ_BODY, b, vel, 0);
                mju_copy3(&velocities(t, o, 0), vel + 3);
            }
            for (int i = 0; i < hulls.shape(0); ++i) {
                int h = int(hu(i, 0)), b = int(hu(i, 1));
                const double *x = d->xpos + 3 * b;
                const double a = pl(3) - mju_dot3(&pl(0), x);
                if (a + hu(i, 4) <= depth(t, h))
                    continue;
                mjtNum local[3];
                mju_mulMatTVec3(local, d->xmat + 9 * b, &pl(0));
                for (int j = int(hu(i, 2)); j < int(hu(i, 3)); ++j)
                    depth(t, h) = std::max(depth(t, h), a - mju_dot3(local, &v(j, 0)));
            }
            for (int k = 0; k < d->ncon; ++k) {
                const mjContact &ct = d->contact[k];
                int a = ct.geom[0], b = ct.geom[1];
                if (ct.efc_address < 0 || a < 0 || b < 0)
                    continue;
                int A = oo(a), B = oo(b);
                if (A < 0 && B < 0)
                    continue;
                mjtNum w[6];
                mj_contactForce(m, d, k, w);
                if (A >= 0 && B >= 0 && A != B && (A == primary || B == primary) && w[0] > 0.) {
                    auto point_speed = [&](int body, mjtNum *result) {
                        mjtNum vel[6], off[3];
                        mj_objectVelocity(m, d, mjOBJ_BODY, body, vel, 0);
                        mju_sub3(off, ct.pos, d->xipos + 3 * body);
                        mju_cross(result, vel, off);
                        mju_addTo3(result, vel + 3);
                    };
                    mjtNum va[3], vb[3], dv[3];
                    point_speed(ob(A), va);
                    point_speed(ob(B), vb);
                    mju_sub3(dv, va, vb);
                    const double slip = std::hypot(mju_dot3(ct.frame + 3, dv), mju_dot3(ct.frame + 6, dv));
                    pair(t, 0) += w[0];
                    pair(t, 1) += slip * w[0];
                }
                int o = -1, g = -1, sign = 0;
                if (A >= 0 && ha(b) >= 0) {
                    o = A;
                    g = b;
                    sign = -1;
                } else if (B >= 0 && ha(a) >= 0) {
                    o = B;
                    g = a;
                    sign = 1;
                } else {
                    for (int item : {A, B})
                        if (item >= 0) {
                            scene(t, item) += w[0];
                            if (record)
                                body(t, item, 17) = std::max(body(t, item, 17), -ct.dist);
                        }
                    continue;
                }
                const int h = ha(g);
                if (record) {
                    wrist(t, h, 9) = std::max(wrist(t, h, 9), -ct.dist);
                    body(t, o, 18) = std::max(body(t, o, 18), -ct.dist);
                    mjtNum net[3];
                    mju_mulMatTVec3(net, ct.frame, w);
                    for (int j = 0; j < 3; ++j)
                        body(t, o, 19 + j) += sign * net[j];
                }
                hand(t, h) += w[0];
                normal(t, o) += w[0];
                if (o == primary)
                    primary_grip(t, h) += w[0];
                if (w[0] > 1.e-6) {
                    V &p = forces[(o * H + h) * 6 + pad(g)];
                    for (int j = 0; j < 3; ++j)
                        p[j] += sign * w[0] * ct.frame[j];
                }
            }
            for (int o = 0; o < O; ++o) {
                for (int j = 0; j < 6 * H; ++j) {
                    auto &x = forces[o * H * 6 + j];
                    double a = mju_norm3(x.data());
                    if (a == 0.)
                        continue;
                    for (int k = j + 1; k < 6 * H; ++k) {
                        auto &y = forces[o * H * 6 + k];
                        double cap = std::max({1.e-12, a, mju_norm3(y.data())});
                        opposed(t, o) = std::max(opposed(t, o), -mju_dot3(x.data(), y.data()) / cap);
                    }
                }
            }
            if (record) {
                for (int o = 0; o < O; ++o) {
                    mju_copy3(&body(t, o, 0), &positions(t, o, 0));
                    mju_copy4(&body(t, o, 3), d->xquat + 4 * ob(o));
                    mju_copy3(&body(t, o, 7), &centers(t, o, 0));
                    body(t, o, 10) = normal(t, o);
                    body(t, o, 11) = scene(t, o);
                    body(t, o, 12) = mju_dot3(&pl(0), &body(t, o, 19));
                    body(t, o, 13) = opposed(t, o);
                    mju_copy3(&body(t, o, 14), &velocities(t, o, 0));
                }
                for (int h = 0; h < H; ++h) {
                    mju_copy3(&wrist(t, h, 0), d->xpos + 3 * rt(h));
                    mju_copy4(&wrist(t, h, 3), d->xquat + 4 * rt(h));
                    wrist(t, h, 7) = depth(t, h);
                    wrist(t, h, 8) = hand(t, h);
                    wrist(t, h, 10) = primary_grip(t, h);
                }
            }
        }
        for (int i = 0; i < mjNWARNING; ++i)
            if (d->warning[i].number)
                throw std::runtime_error("MuJoCo warning in execution rollout");
    }
    if (record)
        return py::make_tuple(bodies, wrists, interaction);
    return py::make_tuple(position, center, velocity, load, support, opposition, floor, hand_load, grip,
                          interaction, orientation);
}
PYBIND11_MODULE(_execution, x) {
    x.def("check", &check);
}
