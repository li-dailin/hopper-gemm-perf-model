#include "model.hpp"
#include <iomanip>
#include <iostream>
#include <tuple>

using namespace hopper;

int main() try {
    Data train;
    std::set<std::tuple<int,int,int,int,int>> seen;
    for (int i=0;i<36;++i) {
        Kernel x{};
        double us;
        if (!(std::cin>>x.m>>x.n>>x.k>>x.bn>>x.stages>>us) || !std::isfinite(us) || us<=0)
            throw std::invalid_argument("invalid training row");
        x.validate();
        if (!seen.emplace(x.m,x.n,x.k,x.bn,x.stages).second)
            throw std::invalid_argument("duplicate training key");
        train.push_back({x,us});
    }
    auto [p,cv]=tune(train);
    std::array<Fit,3> fits;
    for (auto model:{Roof,Wave,Ring}) fits[model]=calibrate(train,model,p);
    std::cout<<std::setprecision(15);
    std::cout<<"rate,lag_us,sync_us,inner_mape_pct,roof_b,roof_s,wave_b,wave_s,ring_b,ring_s\n";
    std::cout<<p.rate<<','<<p.latency<<','<<p.sync<<','<<100*cv;
    for (auto fit:fits) std::cout<<','<<fit.intercept<<','<<fit.scale;
    std::cout<<"\nm,n,k,bn,stage,ctas,shared,slots,slots96,slots128,waves,dense_us,stream_us,wait_us,math_us,barrier_us,out_us,roof,wave,ring\n";
    for (int i=0;i<3;++i) {
        int m,n,k;
        if (!(std::cin>>m>>n>>k)) throw std::invalid_argument("missing test geometry");
        for (auto& r:train) if (r.x.family()==Family{n,k})
            throw std::invalid_argument("family leakage");
        for (int bn:{64,128}) for (int stage:{2,3,4}) {
            Kernel x{m,n,k,bn,stage};
            const auto t=simulate(x,p);
            std::cout<<m<<','<<n<<','<<k<<','<<bn<<','<<stage<<','<<x.blocks()<<','<<x.shared()
                     <<','<<x.slots()<<','<<x.slots(96)<<','<<x.slots(128)<<','<<t.waves
                     <<','<<x.dense()<<','<<x.stream()<<','<<t.ready_wait<<','<<t.math
                     <<','<<t.barrier<<','<<t.output;
            for (auto model:{Roof,Wave,Ring})
                std::cout<<','<<fits[model].predict(x,raw(model,x,p));
            std::cout<<'\n';
        }
    }
    std::string extra;
    if (std::cin>>extra) throw std::invalid_argument("unexpected query labels");
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 2;
}
