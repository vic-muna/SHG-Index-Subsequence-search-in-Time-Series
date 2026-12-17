// metrics.h
#pragma once
#include <queue>
#include <unordered_set>
#include <vector>
#include <algorithm>

template <typename TableInt>
inline double calculateRecall(size_t query_idx,
                              size_t K,
                              std::priority_queue<std::pair<float, TableInt>> result,
                              const std::vector<std::vector<TableInt>>& groundtruth) {
    if (K == 0 || query_idx >= groundtruth.size()) return 0.0;

    std::unordered_set<TableInt> gt_set;
    const auto& gt = groundtruth[query_idx];
    size_t gt_limit = std::min(K, gt.size());
    for (size_t i = 0; i < gt_limit; ++i) {
        gt_set.insert(gt[i]);
    }

    size_t hits = 0;
    while (!result.empty()) {
        if (gt_set.count(result.top().second)) {
            ++hits;
        }
        result.pop();
    }

    return static_cast<double>(hits) / static_cast<double>(gt_limit);
}

template <typename TableInt, typename Space>
inline std::vector<std::vector<TableInt>> computeGroundTruth(
    const Space& space,
    const float* data,
    size_t num_windows,
    size_t num_queries,
    size_t K) {
    std::vector<std::vector<TableInt>> gt(num_queries);

    for (size_t q = 0; q < num_queries; ++q) {
        const float* q_ptr = data + q;
        std::priority_queue<std::pair<float, TableInt>> top_k;

        for (size_t i = 0; i < num_windows; ++i) {
            float d = space.query_distance(q_ptr, i);
            if (top_k.size() < K) {
                top_k.emplace(d, static_cast<TableInt>(i));
            } else if (d < top_k.top().first) {
                top_k.pop();
                top_k.emplace(d, static_cast<TableInt>(i));
            }
        }

        gt[q].reserve(top_k.size());
        while (!top_k.empty()) {
            gt[q].push_back(top_k.top().second);
            top_k.pop();
        }
    }
    return gt;
}