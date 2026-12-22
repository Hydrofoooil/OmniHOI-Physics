// Candidate-only bridge to MuJoCo. Accept/reject replays still use the complete
// upstream recorder. The simulator, control ticks and mj_step are the same.
// No timestep skipping or approximate collision proxy is used here.
#include <mujoco/mujoco.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using Integers = std::vector<int>;
using Matrix = std::vector<Integers>;
using Groups = std::vector<Matrix>;
template<class T> using Array = py::array_t<T, py::array::c_style | py::array::forcecast>;

struct Gap {
    double lower;
    int a, b;
};
struct Force {
    double magnitude, x, y, z;
    int digit;
};

// Same bounding-sphere pruning, tested in the same stable order as the
// _min_geom_distance method in omnihoi_physics.shadow_simulation.
static double distance(const mjModel* m, mjData* d, const Integers& fingers,
                       const Integers& objects, std::vector<Gap>& work) {
    work.clear();
    double best = 0.1;
    for (int a : fingers) {
        const auto* p = d->geom_xpos + 3*a;
        for (int b : objects) {
            const auto* q = d->geom_xpos + 3*b;
            double x=p[0]-q[0], y=p[1]-q[1], z=p[2]-q[2];
            double lb=std::sqrt(x*x+y*y+z*z)-m->geom_rbound[a]-m->geom_rbound[b];
            if (lb < best) work.push_back({lb,a,b});
        }
    }
    std::stable_sort(work.begin(), work.end(), [](const Gap& a, const Gap& b){return a.lower<b.lower;});
    mjtNum line[6];
    for (auto pair : work) {
        if (pair.lower >= best || best <= 0.) break;
        best = std::min(best, mj_geomDistance(m,d,pair.a,pair.b,best,line));
    }
    return std::max(0.,best);
}

static py::tuple simulate(py::object model, py::object data, Array<double> command,
    const Integers& mocap, const Matrix& ctrl, const Integers& body,
    Array<int> hand_owner, Array<int> object_owner, Array<int> expected,
    const Integers& assignment, const Groups& links, const Matrix& object_geoms,
    int substeps, int skip, bool record, const py::args& options) {
    if (options.size()>8) throw std::invalid_argument("extra options");
    const bool substep_depth = options.size()>=1 && options[0].cast<bool>();
    const bool split_digits = options.size()>=2;
    const bool share_opposition = options.size()>=3 && options[2].cast<bool>();
    const bool loaded_penalty = options.size()>=4 && options[3].cast<bool>();
    const bool compliance = options.size()>=5 && options[4].cast<bool>();
    const bool interval_load=options.size()>=6 && options[5].cast<bool>();
    const bool all_objects=options.size()>=7 && options[6].cast<bool>();
    if(interval_load && (!loaded_penalty||!substep_depth)) throw std::invalid_argument("interval load requires depth and pressure terms");
    const Integers digits=split_digits ? options[1].cast<Integers>() : Integers{};
    static_assert(sizeof(mjtNum)==sizeof(double));
    auto* m=reinterpret_cast<const mjModel*>(model.attr("_address").cast<uintptr_t>());
    auto* d=reinterpret_cast<mjData*>(data.attr("_address").cast<uintptr_t>());
    if (mj_version()!=mjVERSION_HEADER) throw std::runtime_error("MuJoCo version mismatch");
    if (split_digits && int(digits.size())!=m->ngeom) throw std::invalid_argument("missing hand label");
    const int H=mocap.size(), O=body.size(), A=command.shape(2)-7;
    const int T=expected.shape(0), L=expected.shape(2);
    if (substeps < 1 || skip < 0 || skip >= T || command.shape(0)!=1+(T-1)*substeps ||
        command.shape(1)!=H || expected.shape(1)!=H || hand_owner.size()!=m->ngeom ||
        object_owner.size()!=m->ngeom || int(links.size())!=H || int(assignment.size())!=H ||
        int(ctrl.size())!=H || int(object_geoms.size())!=O)
        throw std::invalid_argument("inconsistent control or scene dimensions");
    for(int h=0;h<H;++h){
        if (mocap[h]<0||mocap[h]>=m->nmocap||int(ctrl[h].size())!=A||int(links[h].size())!=L)
            throw std::invalid_argument("inconsistent hand layout");
        for (int i:ctrl[h]) if (i<0||i>=m->nu) throw std::invalid_argument("bad actuator id");
        for (auto& group:links[h]) for(int g:group)
            if (g<0||g>=m->ngeom) throw std::invalid_argument("bad hand geom id");
    }
    for (int i:body) if (i<0||i>=m->nbody) throw std::invalid_argument("bad object body id");
    for (auto& group:object_geoms) for (int g:group)
        if (g<0||g>=m->ngeom) throw std::invalid_argument("bad object geom id");
    const int N=record ? T-skip : 0;
    Array<double> pos({N,O,3}), quat({N,O,4}), dist({N,H,L}), opposition({N,H}), depth({N,H});
    Array<double> penetration_load({N,H});
    auto load=penetration_load.mutable_unchecked<2>();
    std::vector<int> first(H);
    for (int h=0;h<H;++h){
        first[h]=h;
        if(share_opposition && assignment[h]>=0) for(int j=0;j<h;++j) {
            if(assignment[j]==assignment[h]){first[h]=j;break;}
        }
    }
    const bool floor_query=options.size()==8;
    Array<double> plane(4), supports(std::vector<py::ssize_t>{0,5}), points(std::vector<py::ssize_t>{0,3});
    if (floor_query) {
        auto values=options[7].cast<py::tuple>();
        if(values.size()!=3) throw std::invalid_argument("bad table arguments");
        plane=values[0].cast<Array<double>>();
        supports=values[1].cast<Array<double>>();
        points=values[2].cast<Array<double>>();
        if (!interval_load || plane.ndim()!=1 || plane.size()!=4 ||
                supports.ndim()!=2 || supports.shape(1)!=5 ||
                points.ndim()!=2 || points.shape(1)!=3)
            throw std::invalid_argument("inconsistent plane query");
    }
    const auto pl=plane.unchecked<1>();
    const auto support=supports.unchecked<2>();
    const auto vertices=points.unchecked<2>();
    for (int s=0;s<supports.shape(0);++s) {
        for(int j=0;j<5;++j)if(!std::isfinite(support(s,j)))throw std::invalid_argument("invalid indices");
        if (support(s,0)<0||support(s,0)>=H||support(s,1)<0||support(s,1)>=m->nbody||
            support(s,2)<0||support(s,3)>points.shape(0)||support(s,2)>=support(s,3))
            throw std::invalid_argument("invalid table support indices");
    }
    auto u=command.unchecked<3>();
    auto want=expected.unchecked<3>(); auto hi=hand_owner.unchecked<1>();auto oi=object_owner.unchecked<1>();
    auto p=pos.mutable_unchecked<3>();auto q=quat.mutable_unchecked<3>();auto gap=dist.mutable_unchecked<3>();
    auto opp=opposition.mutable_unchecked<2>();auto dep=depth.mutable_unchecked<2>();
    {
        py::gil_scoped_release release;
        std::vector<Gap> work;
        std::vector<std::vector<Force>> forces(H);
        std::vector<double> accumulation(H);
        auto table_depth=[&](int k){
            if(!floor_query) return;
            for(int i=0;i<supports.shape(0);++i){
                const int h=int(support(i,0)),b=int(support(i,1));
                const double* p=d->xpos+3*b;
                const double a=pl(3)-(pl(0)*p[0]+pl(1)*p[1]+pl(2)*p[2]);
                if(a+support(i,4)<=dep(k,h)) continue;
                mjtNum n[3];mju_mulMatTVec3(n,d->xmat+9*b,&pl(0));
                for(int j=int(support(i,2));j<int(support(i,3));++j){
                    const double val=a-(n[0]*vertices(j,0)+n[1]*vertices(j,1)+n[2]*vertices(j,2));
                    dep(k,h)=std::max(dep(k,h),val);
                }
            }
        };
        for (int f=0; f<T; ++f) {
            const int k=f-skip;
            if (record && k>=0) for(int h=0;h<H;++h) {
                dep(k,h)=0.;
                load(k,h)=0.;
            }
            // At f=0 the caller has restored the exact integration state,
            // or has initialized the scene and run mj_forward once.
            if (f) for (int s=1;s<=substeps;++s) {
                int i=(f-1)*substeps+s;
                for (int h=0;h<H;++h) {
                    mju_copy3(d->mocap_pos+3*mocap[h], &u(i,h,0));
                    mju_copy4(d->mocap_quat+4*mocap[h], &u(i,h,3));
                    for(int a=0;a<A;++a) d->ctrl[ctrl[h][a]]=u(i,h,7+a);
                }
                mj_step(m,d);
                // Count the deepest active contact per 60 Hz interval. The
                // leading endpoint belongs to the previous frozen interval.
                if (record && substep_depth && k>0 && s<substeps) {
                    table_depth(k);
                    if(interval_load) std::fill(accumulation.begin(),accumulation.end(),0.);
                    for (int i=0;i<d->ncon;++i) {
                        const auto& c=d->contact[i];
                        if(c.efc_address<0||c.geom[0]<0||c.geom[1]<0||(!interval_load&&c.dist>=0.))continue;
                        int a=c.geom[0],b=c.geom[1];
                        int h=hi(a),o=oi(b);
                        if(h<0||h>=H||o<0){h=hi(b);o=oi(a);}
                        if(h<0||h>=H||o<0||(!all_objects&&o!=assignment[h])) continue;
                        dep(k,h)=std::max(dep(k,h),-c.dist);
                        if(interval_load){
                            mjtNum vec[6];mj_contactForce(m,d,i,vec);
                            const double overlap=std::max(0.,(compliance ? c.includemargin : 0.)-c.dist);
                            accumulation[h]+=vec[0]*overlap*overlap;
                        }
                    }
                    if(interval_load)for(int h=0;h<H;++h)load(k,h)=std::max(load(k,h),accumulation[h]);
                }
            }
            if (!record || f<skip) continue;
            table_depth(k);
            for (int o=0;o<O;++o) {
                mju_copy3(&p(k,o,0),d->xpos+3*body[o]);
                mju_copy4(&q(k,o,0),d->xquat+4*body[o]);
            }
            for (int h=0;h<H;++h) {
                forces[h].clear();
                opp(k,h)=0.;
                accumulation[h]=0.;
                for (int l=0;l<L;++l) {
                    int o=want(f,h,l);
                    if (o>=O) throw std::invalid_argument("bad contact object index");
                    gap(k,h,l)=o<0 ? 0. : distance(m,d,links[h][l],object_geoms[o],work);
                }
            }
            for(int i=0;i<d->ncon;++i) {
                const auto& c=d->contact[i];
                if(c.efc_address<0||c.geom[0]<0||c.geom[1]<0)continue;
                int a=c.geom[0], b=c.geom[1];
                int h=hi(a), sign=1,o=oi(b);
                if(h<0||h>=H||o<0){h=hi(b);o=oi(a);sign=-1;}
                if(h<0||h>=H||o<0||(!all_objects&&o!=assignment[h]))continue;
                dep(k,h)=std::max(dep(k,h),-c.dist);
                mjtNum vec[6];mj_contactForce(m,d,i,vec);
                if (loaded_penalty) {
                    const double intrusion=std::max(0.,(compliance ? c.includemargin : 0.)-c.dist);
                    accumulation[h]+=vec[0]*intrusion*intrusion;
                }
                // Non-assigned objects can resist a finger, but cannot
                // supply the opposing contact for the grasped object.
                if(o!=assignment[h])continue;
                Force v{vec[0],sign*c.frame[0],sign*c.frame[1],sign*c.frame[2],
                        split_digits ? 8*h+digits[(sign==1)?a:b] : -1};
                const int owner=first[h];
                for(const auto& w:forces[owner]){
                    if (split_digits && w.digit==v.digit) continue;
                    const double dot=w.x*v.x+w.y*v.y+w.z*v.z;
                    opp(k,owner)=std::max(opp(k,owner),std::min(v.magnitude,w.magnitude)*std::max(0.,-dot));
                }
                forces[owner].push_back(v);
            }
            if(loaded_penalty)for(int h=0;h<H;++h)load(k,h)=std::max(load(k,h),accumulation[h]);
            if (share_opposition) for(int h=0;h<H;++h) opp(k,h)=opp(k,first[h]);
        }
    }
    if (loaded_penalty) return py::make_tuple(pos,quat,dist,opposition,depth,penetration_load);
    return py::make_tuple(pos,quat,dist,opposition,depth);
}

PYBIND11_MODULE(_candidate_steps, m) {
    m.def("simulate", &simulate);
}
