#pragma once
#include "../hnswlib/hnswlib.h"
#include <vector>
#include <cmath>
#include <limits>
#include <algorithm>

/*
This class mainly makes sure that only space for pointers gets initialized and not whole windows of Time Series
Segments. Furthermore, it calculates distances between windows/nodes on the fly.
*/

class TimeSeriesSpace {
private:
    const float* data_;
    size_t window_size_;
    size_t num_windows_;

    std::vector<float> means_;
    std::vector<float> stds_;

public:
    TimeSeriesSpace(const float* data, size_t window_size, size_t num_total_floats) {
        data_ = data;
        window_size_ = window_size;
        num_windows_ = num_total_floats - window_size + 1;

        means_.resize(num_windows_);
        stds_.resize(num_windows_);
        
        // TODO: calculate rolling means and standard deviations
        double rolling_mean{0};
        double mean{0};
        double rolling_sum_sq{0};
        double variance{0};
        
        for (size_t i = 0; i < window_size; i++)
        {
            rolling_mean += data[i];
            double val = static_cast<double>(data[i]);
            rolling_sum_sq += val * val;
        }

        mean = rolling_mean / window_size;
        means_[0] = mean;

        variance = (rolling_sum_sq / window_size) - (mean * mean);
        stds_[0] = std::sqrt(std::max(0.0, variance));
        
        for (size_t i = window_size; i < num_total_floats; i++)
        {
            rolling_mean += data[i];
            rolling_mean -= data[i - window_size];

            double val = static_cast<double>(data[i]);
            double old_val = static_cast<double>(data[i - window_size]);

            rolling_sum_sq += val * val;
            rolling_sum_sq -= old_val * old_val;

            mean = rolling_mean / window_size;
            means_[i - window_size + 1] = mean;

            variance = (rolling_sum_sq / window_size) - (mean * mean);
            stds_[i - window_size + 1] = std::sqrt(std::max(0.0, variance));
        }
    }   

    const float* getWindowPtr(size_t window_idx) const{
        return &data_[window_idx];
    }

    float getMean(size_t window_idx) const{
        return means_[window_idx];
    }

    float getStd(size_t window_idx) const{
        return stds_[window_idx];
    }

    ~TimeSeriesSpace() {}

    float distance_wrapper(unsigned int idx1, unsigned int idx2) const {

        // exclusion zone because overlapping windows are too similar
        if (std::abs(static_cast<long long>(idx1) - static_cast<long long>(idx2)) <= static_cast<long long>(window_size_ / 2)){
            return std::numeric_limits<float>::max();
        }

        const float* vec1 = data_ + idx1;
        const float* vec2 = data_ + idx2;
        float mu1 = means_[idx1];
        float sigma1 = stds_[idx1];
        float mu2 = means_[idx2];
        float sigma2 = stds_[idx2];

        float res = 0.0f;
        for (size_t i = 0; i < window_size_; ++i) {
            float norm1 = (vec1[i] - mu1) / sigma1;
            float norm2 = (vec2[i] - mu2) / sigma2;

            float diff = norm1 - norm2;
            res += diff * diff; 
        }

        return res;
    }

    float query_distance(const float* query, float mu_q, float sigma_q, size_t idx) const {
        const float* vec = data_ + idx;
        float mu = means_[idx];
        float sigma = stds_[idx];
        
        float inv_sigma_q = (sigma_q > 1e-6f) ? (1.0f / sigma_q) : 0.0f;
        float inv_sigma = (sigma > 1e-6f) ? (1.0f / sigma) : 0.0f;
        
        float res = 0.0f;
        for (size_t i = 0; i < window_size_; ++i) {
            float norm_q = (query[i] - mu_q) * inv_sigma_q;
            float norm_v = (vec[i] - mu) * inv_sigma;
            float diff = norm_q - norm_v;
            res += diff * diff;
        }
        return res;
    }
};