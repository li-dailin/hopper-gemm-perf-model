#include "../src/model.hpp"
#include <cassert>
#include <iostream>

using namespace hopper;

int main() {
    const Kernel x{512,1024,1024,64,3};
    assert(x.blocks()==128 && x.shared()==49176 && x.slots()==4);
    const Kernel y{1536,3584,1536,128,4};
    assert(y.blocks()==672 && y.shared()==98336 && y.slots()==2);
    assert(simulate(y,{}).waves==3);
    const Kernel z{1024,1536,4096,64,2};
    assert(z.slots()==7 && z.slots(96)==5 && z.slots(128)==4);
    // One transfer, one compute and one store. No overlap is possible.
    const Kernel single{64,64,64,64,2};
    const auto t=simulate(single,{4,.18,.01});
    const double analytic=(16384.+16384.)*sms/(4*hbm)+.18+.01+single.sm_compute();
    assert(std::abs(analytic-t.total())<1e-10);
    assert(raw(Roof,x,{})<=raw(Wave,x,{}));
    assert(simulate(x,{4,.36,.04}).total()>=simulate(x,{4,.06,.01}).total());
    assert(simulate(y,{}).math>=y.dense()-1e-10);
    for (auto bad:{Kernel{16,1024,1024,64,3}, Kernel{64,96,1024,64,3},
                   Kernel{64,128,97,64,3}, Kernel{64,128,128,128,5}}) {
        try { simulate(bad,{}); assert(false); }
        catch (const std::invalid_argument&) {}
    }
    std::cout<<"C++ geometry, residency, waves, single-tile timeline and invalid layouts OK\n";
}
