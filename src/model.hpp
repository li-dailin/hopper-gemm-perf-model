#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace hopper {
using Family = std::pair<int,int>;
constexpr int sms=132;
constexpr double peak=835.5e6, hbm=4.8e6; // dense FLOP/us, bytes/us
inline int ceil_div(int a,int b) { return (a+b-1)/b; }

struct Kernel {
    int m,n,k,bn,stages;

    void validate() const {
        if (m<=0 || n<=0 || k<=0 || m>65536 || n>65536 || k>65536 || m%64 || k%64 || (bn!=64 && bn!=128) ||
            n%bn || stages<2 || stages>4)
            throw std::invalid_argument("unsupported unmasked kernel");
    }
    Family family() const { return {n,k}; }
    int blocks() const { return (m/64)*(n/bn); }
    int shared() const { return stages*(2*64*(64+bn)+8); }
    int slots(int registers=0) const {
        int cap=std::min({32,64/4,228*1024/shared()});
        if (registers>0) cap=std::min(cap,65536/(128*registers));
        return cap;
    }
    double dense() const { return 2.*m*n*k/peak; }
    double stream() const { return (2.*k*(m+n)+4.*m*n)/hbm; }
    double sm_compute() const { return 2.*64*bn*64*sms/peak; }
};

struct Timing {
    double rate=2, latency=.06, sync=.01;
};
struct Timeline {
    double ready_wait=0, math=0, barrier=0, output=0;
    int waves=0;
    double total() const { return ready_wait+math+barrier+output; }
};

// Slowest SM under even assignment. CTAs within one wave share a lockstep ring.
inline Timeline simulate(const Kernel& x,Timing p,int registers=0) {
    x.validate();
    const int slots=x.slots(registers);
    if (slots==0 || p.rate<=0 || p.latency<0 || p.sync<0)
        throw std::invalid_argument("infeasible model");
    Timeline result;
    int remain=ceil_div(x.blocks(),sms);
    while (remain>0) {
        const int count=std::min(slots,remain);
        const double bw=p.rate*hbm/sms;
        const double load=count*2.*64*(64+x.bn)/bw;
        const double mma=count*x.sm_compute();
        std::array<double,4> free_at{};
        double copied=0, consumed=0;
        for (int i=0;i<x.k/64;++i) {
            double& slot=free_at[i%x.stages];
            copied=std::max(copied,slot)+load;
            const double begin=std::max(consumed,copied+p.latency);
            result.ready_wait+=begin-consumed;
            result.barrier+=p.sync;
            result.math+=mma;
            consumed=begin+p.sync+mma;
            slot=consumed;
        }
        result.output+=count*4.*64*x.bn/bw;
        ++result.waves;
        remain-=count;
    }
    return result;
}

enum Model { Roof, Wave, Ring };
inline double raw(Model kind,const Kernel& x,Timing p) {
    if (kind==Ring) return simulate(x,p).total();
    const double compute=kind==Roof?x.dense():ceil_div(x.blocks(),sms)*x.sm_compute()*(x.k/64);
    return std::max(x.stream(),compute);
}

struct Row { Kernel x; double us; };
using Data=std::vector<Row>;
struct Fit {
    double intercept=0,scale=1;
    double predict(const Kernel& x,double value) const {
        return std::max(x.dense(),intercept+scale*value);
    }
};

inline Fit calibrate(const Data& train,Model kind,Timing p) {
    if (train.empty()) throw std::invalid_argument("no training rows");
    std::vector<double> feature;
    for (const auto& r:train) feature.push_back(raw(kind,r.x,p));
    Fit best;
    double loss=std::numeric_limits<double>::infinity();
    for (int q=0;q<=24;++q) {
        const double offset=q*.25;
        std::vector<double> ratios;
        for (size_t j=0;j<train.size();++j)
            ratios.push_back(std::max(0.,train[j].us-offset)/feature[j]);
        std::sort(ratios.begin(),ratios.end());
        const size_t n=ratios.size();
        Fit fit{offset,std::max(.01,(ratios[(n-1)/2]+ratios[n/2])/2)};
        double error=0;
        for (size_t j=0;j<train.size();++j)
            error+=std::abs(fit.predict(train[j].x,feature[j])/train[j].us-1);
        if (error<loss) { loss=error; best=fit; }
    }
    return best;
}

inline std::pair<Timing,double> tune(const Data& train) {
    std::set<Family> families;
    for (const auto& r:train) families.insert(r.x.family());
    if (families.size()!=2) throw std::invalid_argument("need two training families");
    Timing selected;
    double best=std::numeric_limits<double>::infinity();
    for (double rate:{2.,4.,8.}) for (double lag:{.06,.18,.36}) for (double sync:{.01,.04}) {
        const Timing p{rate,lag,sync};
        double score=0;
        for (auto family:families) {
            Data inner,validation;
            for (const auto& r:train)
                (r.x.family()==family?validation:inner).push_back(r);
            auto f=calibrate(inner,Ring,p);
            double total=0;
            for (const auto& r:validation)
                total+=std::abs(f.predict(r.x,raw(Ring,r.x,p))/r.us-1);
            score+=total/(2*validation.size());
        }
        if (score<best) { best=score; selected=p; }
    }
    return {selected,best};
}
} // namespace hopper
