#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

// Independent dense FP64 oracle. Reconstruct chronological K,V from unpaged
// projection inputs. No device strides, blocked-matrix indexing or row reductions.
namespace validation {
inline double decode(uint16_t x) {
    uint32_t b=uint32_t(x)<<16;
    float v;
    std::memcpy(&v,&b,sizeof(v));
    return v;
}
constexpr int layerOutput=64*16*128;
inline void dense(const uint16_t* source, const uint16_t* query, double* result) {
    constexpr int S=2048, D=128, H=8, stride=D*H;
    std::vector<double> k(S*D), v(S*D), scores(S);
    for (int h=0;h<H;h++) {
        for (int t=0;t<S;t++) for (int d=0;d<D;d++) {
            int addr=t*stride+h*D+d;
            k[d*S+t]=decode(source[addr]);
            v[t*D+d]=decode(source[S*stride+addr]);
        }
        for (int i=0;i<64;i++) for (int part=0;part<2;part++) {
            const int row=(i*16+2*h+part)*D;
            std::fill(scores.begin(),scores.end(),0.0);
            for (int d=0;d<D;d++) {
                const double scale=decode(query[row+d]);
                for (int t=0;t<S;t++)scores[t]+=scale*k[d*S+t];
            }
            const double mx=*std::max_element(scores.begin(),scores.end());
            double denom=0;
            std::fill_n(result+row,D,0.0);
            for (int t=0;t<S;t++) {
                const double weight=std::exp((scores[t]-mx)/std::sqrt(double(D)));
                denom+=weight;
                for (int d=0;d<D;d++)result[row+d]+=weight*v[t*D+d];
            }
            for (int d=0;d<D;d++)result[row+d]/=denom;
        }
    }
}
struct Error {
    double maximum=0, diff2=0, norm2=0;
    std::size_t count=0;
    void add(const float* actual, const double* oracle, std::size_t n) {
        for(std::size_t i=0;i<n;i++) {
            if(!std::isfinite(actual[i]) || !std::isfinite(oracle[i]))throw std::runtime_error("nonfinite");
            const double delta=double(actual[i])-oracle[i];
            maximum=std::max(maximum,std::abs(delta));
            diff2+=delta*delta;
            norm2+=oracle[i]*oracle[i];
        }
        count+=n;
    }
    double relative()const {
        if(norm2==0.0)return diff2==0.0?0.0:INFINITY;
        return std::sqrt(diff2/norm2);
    }
    bool ok()const{return count>0 && maximum<2e-5 && relative()<1e-4;}
};
}  // namespace validation
