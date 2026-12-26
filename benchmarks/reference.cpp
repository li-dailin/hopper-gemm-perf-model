// int8 storage, int32 accumulation. Four-by-four CPU blocks.
#include <cstdint>
#ifdef __ARM_FEATURE_DOTPROD
#include <arm_neon.h>
#endif

extern "C" void reference(const int8_t* a,const int8_t* b,int32_t* c,int m,int n,int k) {
    for(int i=0;i<m;i+=4) for(int j=0;j<n;j+=4) {
#ifdef __ARM_FEATURE_DOTPROD
        int32x4_t acc[4][4]={};
        for(int t=0;t<k;t+=16) {
            int8x16_t u[4],v[4];
            for(int p=0;p<4;p++) {
                u[p]=vld1q_s8(a+(i+p)*k+t);
                v[p]=vld1q_s8(b+(j+p)*k+t);
            }
            for(int p=0;p<4;p++) for(int q=0;q<4;q++)
                acc[p][q]=vdotq_s32(acc[p][q],u[p],v[q]);
        }
        for(int p=0;p<4;p++) for(int q=0;q<4;q++) c[(i+p)*n+j+q]=vaddvq_s32(acc[p][q]);
#else
        for(int p=i;p<i+4;p++) for(int q=j;q<j+4;q++) {
            int32_t sum=0;
            for(int t=0;t<k;t++) sum+=a[p*k+t]*b[q*k+t];
            c[p*n+q]=sum;
        }
#endif
    }
}
