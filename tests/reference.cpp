#include "../benchmarks/reference.cpp"
#include <cassert>
#include <iostream>

int main() {
    constexpr int m=8, n=12, k=32;
    int8_t a[m*k], b[n*k];
    int32_t c[m*n];
    for (int i=0;i<m*k;++i) a[i]=(i%5)-2;
    for (int i=0;i<n*k;++i) b[i]=((i*i+3*i)%5)-2;
    reference(a,b,c,m,n,k);
    for (int i=0;i<m;++i) for (int j=0;j<n;++j) {
        int64_t dot=0;
        for (int t=0;t<k;++t) dot+=a[i*k+t]*b[j*k+t];
        assert(c[i*n+j]==dot);
    }
    std::cout<<"CPU integer reference: 96/96 entries exact\n";
}
