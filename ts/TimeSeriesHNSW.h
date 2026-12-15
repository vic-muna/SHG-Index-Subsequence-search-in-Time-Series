#pragma once

#include "TimeSeriesSpace.h"
#include <iostream>
#include <stdexcept>
#include <stdlib.h>
#include <memory>

#include "../hnswlib/hnswlib.h"
#include "../pgm/pgm_index_dynamic.hpp"

/*
TimeSeriesHNSW sets up the memory layout for the index by allocating the contiguous Level 0 buffer 
(where all nodes and their 8-byte window indices live), computing the SHG compression level sizes, 
and initializing the pointer array for upper-level connections. It also declares searchKnn, saveIndex, 
and addDataPoint method as the foundation for searching, saving, and inserting nodes.
*/

template<typename dist_t>
class TimeSeriesHNSW{
public:
    using tableint = unsigned int;          // refers to ID's of windows
    using linklistsizeint = unsigned int;   // refers to the 4-byte header block at the start of every neighbor list (i.e., get_linklist / get_linklist0)

    static const unsigned char DELETE_MARK = 0x01;

    TimeSeriesSpace *ts_space_; 
    size_t window_size_;

    size_t size_links_per_element_{0};  // saves memory requirement for a singular node/window in level >0 (num of neighbours, list of neighbours)
    size_t size_data_per_element_{0};   // saves memory requirement for a singular node/window in level 0 (num of neighbours, list of neighbours)

    char *data_rep_memory_{nullptr};    // saves the level >0 compressed PAA values for all nodes/windows
    char *level0_memory_{nullptr};      // level0_memory_ saves the level 0 id + neighbor list of each window contiguously
    char **linkLists_{nullptr};         // array of pointers to dynamically add memory for id's + neighbors to nodes that get places higher than level 0

    size_t data_rep_size_{0};   // The total number of floats needed to store all compressed upper levels (Level 1 up to maxFixLevel_) for a single window.

    unsigned int maxFixLevel_{0};   // tracks highest available level, base layer in HNSW is layer 0
    unsigned int k_{4};             // determines the compression multiplier for windows, also for determining amount of layers

    size_t M_{0};       // maximum number of nodes in level >0
    size_t maxM0_{0};   // maximum number of nodes in level 0
    
    int maxlevel_{-1};
    int enterpoint_node_{-1};
    size_t max_elements_{0};
    size_t ef_construction_{0};

    size_t offsetLevel0_{0};
    size_t label_offset_{0};

    pgm::DynamicPGMIndex<dist_t, int> Shortcuts;
    int shortcutsSize;
    std::vector<dist_t> denseDensity;
    dist_t dis_bound{0};
    
    std::default_random_engine level_generator_;
    double mult_{0.0}; // for random number/level generation

    std::vector<int> element_levels_;

    std::unique_ptr<hnswlib::VisitedListPool> visited_list_pool_{nullptr};

    TimeSeriesHNSW(
        TimeSeriesSpace *space, 
        size_t window_size, 
        size_t num_windows, 
        size_t M = 16,
        size_t random_seed = 100,
        size_t ef_construction = 200) {

        ts_space_ = space;
        window_size_ = window_size;
        max_elements_ = num_windows;
        M_ = M;
        maxM0_ = M * 2;
        ef_construction_ = ef_construction;
        level_generator_.seed(random_seed);

        mult_ = 1.0 / log(1.0 * M);
        

        // determine maxFixLevel_ and data_rep_size based on window size
        int dim = window_size;
        data_rep_size_ = 0;
        maxFixLevel_ = 0;
        while(dim/k_>=k_){
            maxFixLevel_++;
            dim = (int) ceil(float(dim)/float(k_));
            data_rep_size_+=dim;
        }

        // consists of header/number neighbours (unsigned int) and array of neighbor id's for levels >0 (M * tableint)
        size_links_per_element_ = sizeof(unsigned int) + M * sizeof(tableint);

        // consists of header/number neighbours (unsigned int) and array of neighbor id's for level 0 (maxM0_ * tableint)
        size_data_per_element_ = sizeof(unsigned int) + maxM0_ * sizeof(tableint);
        level0_memory_ = (char *) malloc(num_windows * size_data_per_element_);
        if (level0_memory_ == nullptr) {
            throw std::runtime_error("Not enough memory for Level 0");
        }
        
        // array of pointers to allocate dynamic space for ID's and neighbor lists for nodes above level 0
        linkLists_ = (char **) malloc(num_windows * sizeof(void *));
        if (linkLists_ == nullptr){
            free(level0_memory_);
            throw std::runtime_error("Not enough memory for link lists");
        }
        memset(linkLists_, 0, num_windows * sizeof(void *));

        // allocates contiguous space for compressed PAA values for all nodes/windows
        if (data_rep_size_ > 0) {
            data_rep_memory_ = (char *) malloc(num_windows * data_rep_size_ * sizeof(float));
            if (data_rep_memory_ == nullptr) {
                free(level0_memory_);
                free(linkLists_);
                throw std::runtime_error("Not enough memory for SHG representations");
            }
        }

        element_levels_.resize(num_windows, 0);

        visited_list_pool_ = std::unique_ptr<hnswlib::VisitedListPool>(new hnswlib::VisitedListPool(1, max_elements_));
        
        std::cout << "Level 0 memory allocated at: " << (void*) level0_memory_ << " | Node size: " << size_data_per_element_ << " bytes." << std::endl;
    }

    struct CompareByFirst {
        constexpr bool operator()(std::pair<dist_t, tableint> const& a, std::pair<dist_t, tableint> const& b) const noexcept {
            return a.first < b.first;
        }
    };

    ~TimeSeriesHNSW(){
        if (level0_memory_ != nullptr) free(level0_memory_);
        if (linkLists_ != nullptr) {
            for (size_t i = 0; i < max_elements_; i++) {
                if (linkLists_[i] != nullptr) free(linkLists_[i]);
            }
            free(linkLists_);
        }
        if (data_rep_memory_ != nullptr) free(data_rep_memory_);
    }

    // returns the compressed size of each node/number of float elements per window, at the given level
    size_t getDatasizeLevel(int level) const{
        if(level == 0) return window_size_;
        else{
            int size_level = window_size_;
            for(int i = 1; i <= level; i++){
                size_level = (int) ceil(float(size_level) / float(k_));
            }
            return size_level;
        }
    }

    void computeQueryStats(const float* query, size_t window_size, float& mu, float& sigma) const {
        double sum = 0.0;
        for (size_t i = 0; i < window_size; ++i) {
            sum += query[i];
        }
        mu = static_cast<float>(sum / window_size);

        double sq_sum = 0.0;
        for (size_t i = 0; i < window_size; ++i) {
            double diff = static_cast<double>(query[i]) - mu;
            sq_sum += diff * diff;
        }
        sigma = static_cast<float>(std::sqrt(sq_sum / window_size));
    }

    // searches layer 0 for the closest ef_search many neighbours and returns those for a given query
    std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst>
    searchBaseLayerQuery(tableint ep_id, const float* query, size_t ef_search) const {
        hnswlib::VisitedList *vl = visited_list_pool_->getFreeVisitedList();
        hnswlib::vl_type *visited_array = vl->mass;
        hnswlib::vl_type visited_array_tag = vl->curV;
    
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates;
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidateSet;
    
        dist_t dist = ts_space_->query_distance(query, ep_id);
        top_candidates.emplace(dist, ep_id);
        dist_t lowerBound = dist;
        candidateSet.emplace(-dist, ep_id);
        visited_array[ep_id] = visited_array_tag;
    
        while (!candidateSet.empty()) {
            std::pair<dist_t, tableint> curr_el_pair = candidateSet.top();
            if ((-curr_el_pair.first) > lowerBound && top_candidates.size() == ef_search) {
                break;
            }
            candidateSet.pop();
        
            tableint curNodeNum = curr_el_pair.second;
            linklistsizeint *data = get_linklist0(curNodeNum);
            size_t size = getListCount(data);
            tableint *datal = (tableint *)(data + 1);
        
            for (size_t j = 0; j < size; j++) {
                tableint candidate_id = *(datal + j);
                if (visited_array[candidate_id] == visited_array_tag) continue;
                visited_array[candidate_id] = visited_array_tag;
            
                dist_t dist1 = ts_space_->query_distance(query, candidate_id);
                if (top_candidates.size() < ef_search || lowerBound > dist1) {
                    candidateSet.emplace(-dist1, candidate_id);
                    top_candidates.emplace(dist1, candidate_id);
                
                    if (top_candidates.size() > ef_search)
                        top_candidates.pop();
                
                    if (!top_candidates.empty())
                        lowerBound = top_candidates.top().first;
                }
            }
        }
        visited_list_pool_->releaseVisitedList(vl);
        return top_candidates;
    }

    std::priority_queue<std::pair<dist_t, tableint>> searchKnn(const float* query, size_t k, size_t ef) const {
        std::priority_queue<std::pair<dist_t, tableint>> result;
        if ((signed)enterpoint_node_ == -1) return result;

        // Precompute query stats once
        float mu_q;
        float sigma_q;
        computeQueryStats(query, window_size_, mu_q, sigma_q);

        
        std::vector<float> rep;     // will hold z-normalized values for a window
        rep.reserve(data_rep_size_ + window_size_);

        float inv_sigma = (sigma_q > 1e-6f) ? (1.0f / sigma_q) : 0.0f;
        for (size_t i = 0; i < window_size_; ++i) {
            rep.push_back((query[i] - mu_q) * inv_sigma);
        }

        int previous_level_pos = 0;

        for (int cur_lev = 1; cur_lev <= maxFixLevel_; cur_lev++){
            int previous_level_size = getDatasizeLevel(cur_lev-1);

            for (int i = 0; i < previous_level_size; i += k_){
                float sum = 0;

                if (i+k_ > previous_level_size){     // This if part comes if the remainder is not divisible by k_. Otherwise same as else block

                    for (int j = i; j < previous_level_size; j++) sum += rep[previous_level_pos + j];
                    float var = float(sum) / float(previous_level_size-i);
                    rep.push_back(var);

                } else {      // This step is Piecewise Aggregate Approximation / PAA -> it calculates the higher level values for the current window
                    
                    for (int j = i; j < i + k_; j++){
                        sum += rep[previous_level_pos + j];
                    }                    
                    
                    float var = float(sum) / float(k_);
                    rep.push_back(var);
                }

            }
            previous_level_pos += previous_level_size;      // goes through all levels above 0
        }


        // Greedy descent from maxlevel_ down to Level 1
        tableint currObj = enterpoint_node_;
        dist_t curdist;
        
        for (int level = maxlevel_; level > 0; level--) {

            curdist = getDisByLevelQuery(rep.data(), currObj, level);

            bool changed = true;
            while (changed) {
                changed = false;
                linklistsizeint *data = get_linklist(currObj, level);
                int size = getListCount(data);
                tableint *datal = (tableint *)(data + 1);
            
                for (int i = 0; i < size; i++) {
                    tableint cand = datal[i];
                    dist_t d = getDisByLevelQuery(rep.data(), cand, level);
                    if (d < curdist) {
                        curdist = d;
                        currObj = cand;
                        changed = true;
                    }
                }
            }
        }
    
        // Beam search on Level 0 with ef_search = std::max(ef, k)
        size_t ef_search = std::max(ef, k);
        auto top_candidates = searchBaseLayerQuery(currObj, rep.data(), ef_search);

        while (top_candidates.size() > k) {
            top_candidates.pop();
        }

        // Move the remaining k elements into the return queue
        while (!top_candidates.empty()) {
            result.emplace(top_candidates.top().first, top_candidates.top().second);
            top_candidates.pop();
        }
        return result;
    }

    std::pair<dist_t, int> getNearestbyLevel(tableint curData, int level){
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates = 
        searchBaseLayer(curData, curData, level); 

        while(top_candidates.size() > 2) {top_candidates.pop();}

        return top_candidates.top();      
    }
    
    void buildShortcuts(size_t num_base){

        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> density_skipLevels;
        
        std::vector<int> levelCounts(maxlevel_+1, 0);
        for(int l:element_levels_){
            int l_ = l;
            while(l_ >=0 ){
                levelCounts[l_] ++;
                l_ --;
            }
        } 
        //density_skipLevels.emplace(0, maxlevel_-1);

        tableint cur_point = 0;
        //for (auto& point_level : element_levels_) {
        for (tableint i = 0; i < num_base; i++) {
            tableint cur_point = i;
            int point_level = element_levels_[i];
            while(point_level > 1){
                int skipLevel = 1;
                int skip_to_level = point_level -2;
                
                auto curlevel_result = getNearestbyLevel(cur_point, point_level);
                if (curlevel_result.second == cur_point) { point_level--; continue; }

                dist_t disx = getDisByLevel(cur_point, curlevel_result.second,point_level);
                //float curlevel_density = curlevel_result.first;

                while(skip_to_level >= 0){
                    auto skiplevel_result = getNearestbyLevel(cur_point, skip_to_level);
                    if (skiplevel_result.second == cur_point) break;

                    //float skiplevel_density = skiplevel_result.first;
                    dist_t constent1 = pow(static_cast<double>(levelCounts[point_level]) / levelCounts[skip_to_level], 2); 
                    //TODO: AI says its possible for constant2_1 can overflow if variables are large
                    dist_t constent2_1 = pow(M_PI, 2 / pow(k_, getDatasizeLevel(point_level))); 
                    dist_t constent2 = pow(constent2_1 / k_, getDatasizeLevel(point_level) * (point_level - skip_to_level));
                    dist_t constent3 = 1;
                    for(int value = getDatasizeLevel(point_level); value <= getDatasizeLevel(skip_to_level)+1; value++){
                        constent3 = constent3*(1.0 / static_cast<double>(value));
                    }
                    dist_t disy = getDisByLevel(cur_point, skiplevel_result.second,skip_to_level);
         
                    if(getDisByLevel(cur_point, curlevel_result.second,skip_to_level) <= disy*2 || pow(disx, getDatasizeLevel(point_level)) <= constent1*constent2*constent3* pow(disy,getDatasizeLevel(skip_to_level))){
                        skipLevel++;
                    }else {break;}

                    skip_to_level --;
                }

                if(skipLevel > 1 || density_skipLevels.size() < ef_construction_){
                    density_skipLevels.emplace(-disx, skipLevel);
                }

                point_level --;
            }
        }

        while(density_skipLevels.size()){
            Shortcuts.insert_or_assign(-density_skipLevels.top().first, density_skipLevels.top().second);
            denseDensity.push_back(-density_skipLevels.top().first);
            density_skipLevels.pop();
        }
        dis_bound = denseDensity[denseDensity.size()-1];
        shortcutsSize = Shortcuts.size(); 

        if (!denseDensity.empty()) {
            dis_bound = denseDensity.back();
        }
   
    }

    //Given the entry data, query data, current level and calculate dis, then return the skipped level
    int levelsSkip(dist_t dis) const {
        
        if(dis > dis_bound) return 1;
        auto it = Shortcuts.lower_bound(dis);
        if(it == Shortcuts.end()) {return 1;}
        return it->second;
    }

    std::priority_queue<std::pair<dist_t, tableint>> searchKnnShortcuts(const float* query, size_t k, size_t ef) const {
        std::priority_queue<std::pair<dist_t, tableint>> result;
        if ((signed)enterpoint_node_ == -1) return result;

        // Precompute query stats once
        float mu_q;
        float sigma_q;
        computeQueryStats(query, window_size_, mu_q, sigma_q);

        std::vector<float> rep;     // will hold z-normalized values for a window
        rep.reserve(data_rep_size_ + window_size_);

        float inv_sigma = (sigma_q > 1e-6f) ? (1.0f / sigma_q) : 0.0f;
        for (size_t i = 0; i < window_size_; ++i) {
            rep.push_back((query[i] - mu_q) * inv_sigma);
        }

        int previous_level_pos = 0;

        for (int cur_lev = 1; cur_lev <= maxFixLevel_; cur_lev++){
            int previous_level_size = getDatasizeLevel(cur_lev-1);

            for (int i = 0; i < previous_level_size; i += k_){
                float sum = 0;

                if (i+k_ > previous_level_size){     // This if part comes if the remainder is not divisible by k_. Otherwise same as else block

                    for (int j = i; j < previous_level_size; j++) sum += rep[previous_level_pos + j];
                    float var = float(sum) / float(previous_level_size-i);
                    rep.push_back(var);

                } else {      // This step is Piecewise Aggregate Approximation / PAA -> it calculates the higher level values for the current window
                    
                    for (int j = i; j < i + k_; j++){
                        sum += rep[previous_level_pos + j];
                    }                    
                    
                    float var = float(sum) / float(k_);
                    rep.push_back(var);
                }

            }
            previous_level_pos += previous_level_size;      // goes through all levels above 0
        }


        // Greedy descent from maxlevel_ down to Level 1
        tableint currObj = enterpoint_node_;
        dist_t curdist;
        
        for (int level = maxlevel_; level > 0; level--) {

            curdist = getDisByLevelQuery(rep.data(), currObj, level);

            bool changed = true;
            while (changed) {
                changed = false;
                linklistsizeint *data = get_linklist(currObj, level);
                int size = getListCount(data);
                tableint *datal = (tableint *)(data + 1);
            
                for (int i = 0; i < size; i++) {
                    tableint cand = datal[i];
                    dist_t d = getDisByLevelQuery(rep.data(), cand, level);
                    if (d < curdist) {
                        curdist = d;
                        currObj = cand;
                        changed = true;
                    }
                }
            }

            if (shortcutsSize >= 100) {
                int skip = levelsSkip(curdist);
                if (skip > 1) {
                    level -= (skip - 1);
                    if (level < 1) level = 1; // for-loop's level-- will land on 0
                }
            }
        }
    
        // Beam search on Level 0 with ef_search = std::max(ef, k)
        size_t ef_search = std::max(ef, k);
        auto top_candidates = searchBaseLayerQuery(currObj, rep.data(), ef_search);

        while (top_candidates.size() > k) {
            top_candidates.pop();
        }

        // Move the remaining k elements into the return queue
        while (!top_candidates.empty()) {
            result.emplace(top_candidates.top().first, top_candidates.top().second);
            top_candidates.pop();
        }
        return result;
    }

    int getRandomLevel(double reverse_size) {
        std::uniform_real_distribution<double> distribution(0.0, 1.0);
        double r = -log(distribution(level_generator_)) * reverse_size;
        return (int) r;
    }

    // return the first 2 Bytes of the header for each list. These bytes contain the number of neighbours for the node.
    unsigned short int getListCount(linklistsizeint * ptr) const {
        return *((unsigned short int *)ptr);
    }

    // returns a pointer to the header for the list of neighbours of a given node (here, node ID).
    linklistsizeint *get_linklist(tableint internal_id, int level) const {
        return (linklistsizeint *) (linkLists_[internal_id] + (level - 1) * size_links_per_element_);
    }

    linklistsizeint *get_linklist0(tableint internal_id) const {
        return (linklistsizeint *) (level0_memory_ + internal_id * size_data_per_element_ + offsetLevel0_);
    }

    // gets the memory address of internalId at the specified level from data_rep_memory_
    char* getDataRepreByLevel(tableint internalId, int level) const {
        size_t size_sum_previous = 0;
        
        for(int i = 1; i < level; i++){
            size_sum_previous += getDatasizeLevel(i);
        } 
        return (data_rep_memory_ + internalId * data_rep_size_ * sizeof(float) + size_sum_previous * sizeof(float));
    }

    const float* getQueryRepreByLevel(const float* query_rep_data, int level) const {
        if (level > maxFixLevel_) level = maxFixLevel_;
        size_t size_sum_previous = 0;
        
        for (int i = 1; i < level; i++){
            size_sum_previous += getDatasizeLevel(i);
        }

        return (query_rep_data + window_size_ + size_sum_previous);
    }

    // calculates the distance between two datapoints in regards to the specified level
    dist_t getDisByLevel(tableint data1, tableint data2, int level) const {
        if (level == 0 || maxFixLevel_ == 0) {
            return ts_space_->distance_wrapper(data1, data2);
        }

        // here, the values pVect1 and pVect2 can only be only one float (level >= maxFixLevel_)
        if(level >= maxFixLevel_){
            float *pVect1 = (float *) getDataRepreByLevel(data1, maxFixLevel_);
            float *pVect2 = (float *) getDataRepreByLevel(data2, maxFixLevel_);
            float t = *pVect1 - *pVect2;
            return t*t;
        }

        float *pVect1 = (float *) getDataRepreByLevel(data1, level);
        float *pVect2 = (float *) getDataRepreByLevel(data2, level);

        int rep_size = getDatasizeLevel(level);
        float res = 0;
        for (int i = 0; i < rep_size; i++) {
            float t = *pVect1 - *pVect2;
            pVect1++;
            pVect2++;
            res += t * t;
        }
        return res;
    }

    // calculates the distance between two datapoints in regards to the specified level
    dist_t getDisByLevelQuery(const float* query_rep_data, tableint data2, int level) const {
        if (level == 0 || maxFixLevel_ == 0) {
            return ts_space_->query_distance(query_rep_data, data2);
        }

        // here, the values pVect1 and pVect2 can only be only one float (level >= maxFixLevel_)
        if(level >= maxFixLevel_){
            const float *pVect1 = getQueryRepreByLevel(query_rep_data, maxFixLevel_);
            const float *pVect2 = reinterpret_cast<const float*> (getDataRepreByLevel(data2, maxFixLevel_));
            float t = *pVect1 - *pVect2;
            return t*t;
        }

        float *pVect1 = (float *) getQueryRepreByLevel(query_rep_data, level);
        float *pVect2 = (float *) getDataRepreByLevel(data2, level);

        int rep_size = getDatasizeLevel(level);
        float res = 0;
        for (int i = 0; i < rep_size; i++) {
            float t = *pVect1 - *pVect2;
            pVect1++;
            pVect2++;
            res += t * t;
        }
        return res;
    }

    // sets the header value of "number of neighbours" of given pointer ptr
    void setListCount(linklistsizeint * ptr, unsigned short int size) const {
        *((unsigned short int*)(ptr)) = size;
    }

    // This function ensures that top_candidates is always M large and ensures diversity in terms of direction of the neighbours. If two candidates are closer to each other than the query node, then the second candidate is thrown out.
    void getNeighborsByHeuristic2(
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> &top_candidates,
        const size_t M,
        int level) {

        if (top_candidates.size() < M) {
            return;
        }

        std::priority_queue<std::pair<dist_t, tableint>> queue_closest;
        std::vector<std::pair<dist_t, tableint>> return_list;
        while (top_candidates.size() > 0) {
            queue_closest.emplace(-top_candidates.top().first, top_candidates.top().second);
            top_candidates.pop();
        }

        while (queue_closest.size()) {
            if (return_list.size() >= M)
                break;
            std::pair<dist_t, tableint> curent_pair = queue_closest.top();
            dist_t dist_to_query = -curent_pair.first;
            queue_closest.pop();
            bool good = true;

            for (std::pair<dist_t, tableint> second_pair : return_list) {

                dist_t curdist = getDisByLevel(second_pair.second, curent_pair.second, level);

                if (curdist < dist_to_query) {
                    good = false;
                    break;
                }
            }
            if (good) {
                return_list.push_back(curent_pair);
            }
        }

        for (std::pair<dist_t, tableint> curent_pair : return_list) {
            top_candidates.emplace(-curent_pair.first, curent_pair.second);
        }
    }
    
    // a new node gets closest neighbours added and new closest neighbours also add the new node to their neighbours. points get replaced if new node is closer.
    tableint mutuallyConnectNewElement(
        size_t window_idx,
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> &top_candidates,
        int level,
        bool isUpdate) {
        size_t Mcurmax = level ? M_ : maxM0_;

        getNeighborsByHeuristic2(top_candidates, M_, level);

        if (top_candidates.size() > M_)
            throw std::runtime_error("Should be not be more than M_ candidates returned by the heuristic");

        std::vector<tableint> selectedNeighbors;
        selectedNeighbors.reserve(M_);
        while (top_candidates.size() > 0) {
            selectedNeighbors.push_back(top_candidates.top().second);
            top_candidates.pop();
        }

        tableint next_closest_entry_point = selectedNeighbors.back();

        // fills the header and neighbour list for the node idx window_idx
        {
            // lock only during the update
            linklistsizeint *ll_cur;
            if (level == 0)
                ll_cur = get_linklist0(window_idx);
            else
                ll_cur = get_linklist(window_idx, level);

            if (*ll_cur && !isUpdate) {
                throw std::runtime_error("The newly inserted element should have blank link list");
            }
            setListCount(ll_cur, selectedNeighbors.size());
            tableint *data = (tableint *) (ll_cur + 1);

            for (size_t idx = 0; idx < selectedNeighbors.size(); idx++) {
                if (data[idx] && !isUpdate)
                    throw std::runtime_error("Possible memory corruption");
                if (level > element_levels_[selectedNeighbors[idx]])
                    throw std::runtime_error("Trying to make a link on a non-existent level");

                data[idx] = selectedNeighbors[idx];
            }
        }

        for (size_t idx = 0; idx < selectedNeighbors.size(); idx++) {

            linklistsizeint *ll_other;
            if (level == 0)
                ll_other = get_linklist0(selectedNeighbors[idx]);
            else
                ll_other = get_linklist(selectedNeighbors[idx], level);

            size_t sz_link_list_other = getListCount(ll_other);

            if (sz_link_list_other > Mcurmax)
                throw std::runtime_error("Bad value of sz_link_list_other");
            if (selectedNeighbors[idx] == window_idx)
                throw std::runtime_error("Trying to connect an element to itself");
            if (level > element_levels_[selectedNeighbors[idx]])
                throw std::runtime_error("Trying to make a link on a non-existent level");

            tableint *data = (tableint *) (ll_other + 1);

            bool is_cur_c_present = false;
            if (isUpdate) {
                for (size_t j = 0; j < sz_link_list_other; j++) {
                    if (data[j] == window_idx) {
                        is_cur_c_present = true;
                        break;
                    }
                }
            }

            // If cur_c is already present in the neighboring connections of `selectedNeighbors[idx]` then no need to modify any connections or run the heuristics.
            if (!is_cur_c_present) {
                if (sz_link_list_other < Mcurmax) {
                    data[sz_link_list_other] = window_idx;
                    setListCount(ll_other, sz_link_list_other + 1);
                } else {
                    // finding the "weakest" element to replace it with the new one

                    dist_t d_max = getDisByLevel(window_idx, selectedNeighbors[idx], level);

                    // Heuristic:
                    std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidates;
                    candidates.emplace(d_max, window_idx);

                    for (size_t j = 0; j < sz_link_list_other; j++) {
                        dist_t d_ = getDisByLevel(data[j], selectedNeighbors[idx], level);

                        candidates.emplace(d_, data[j]);
                    }

                    getNeighborsByHeuristic2(candidates, Mcurmax, level);

                    int indx = 0;
                    while (candidates.size() > 0) {
                        data[indx] = candidates.top().second;
                        candidates.pop();
                        indx++;
                    }

                    setListCount(ll_other, indx);
                }
            }
        }

        return next_closest_entry_point;
    }
    
    // searches current layer for the closest ef_construction_ many neighbours and returns those
    std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst>
    searchBaseLayer(tableint ep_id, tableint window_idx, int level) {
        hnswlib::VisitedList *vl = visited_list_pool_->getFreeVisitedList();
        hnswlib::vl_type *visited_array = vl->mass;
        hnswlib::vl_type visited_array_tag = vl->curV;

        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates;
        std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> candidateSet;

        dist_t lowerBound;
        dist_t dist = getDisByLevel(window_idx, ep_id, level);
        top_candidates.emplace(dist, ep_id);
        lowerBound = dist;
        candidateSet.emplace(-dist, ep_id);
        visited_array[ep_id] = visited_array_tag;

        while (!candidateSet.empty()) {
            std::pair<dist_t, tableint> curr_el_pair = candidateSet.top();
            if ((-curr_el_pair.first) > lowerBound && top_candidates.size() == ef_construction_) {
                break;
            }
            candidateSet.pop();

            tableint curNodeNum = curr_el_pair.second;

            linklistsizeint *data;  
            if (level == 0) {
                data = get_linklist0(curNodeNum);
            } else {
                data = get_linklist(curNodeNum, level);
            }
            size_t size = getListCount(data);
            tableint *datal = (tableint *) (data + 1);


            for (size_t j = 0; j < size; j++) {
                tableint candidate_id = *(datal + j);

                if (visited_array[candidate_id] == visited_array_tag) continue;
                visited_array[candidate_id] = visited_array_tag;

                dist_t dist1 = getDisByLevel(window_idx, candidate_id, level);

                if (top_candidates.size() < ef_construction_ || lowerBound > dist1) {
                    candidateSet.emplace(-dist1, candidate_id);

                    top_candidates.emplace(dist1, candidate_id);

                    if (top_candidates.size() > ef_construction_)
                        top_candidates.pop();

                    if (!top_candidates.empty())
                        lowerBound = top_candidates.top().first;
                }
            }
        }
        visited_list_pool_->releaseVisitedList(vl);

        return top_candidates;
    }
    
    void addDataPoint(size_t window_idx) {

        int curlevel = getRandomLevel(mult_);
        element_levels_[window_idx] = curlevel;

        // reserve memory/set memory to 0 in level 0 for window_idx
        memset(level0_memory_ + window_idx * size_data_per_element_, 0, size_data_per_element_);

        std::vector<float> rep;     // will hold z-normalized values for a window
        rep.reserve(data_rep_size_ + window_size_);

        const float* raw_window = ts_space_->getWindowPtr(window_idx);
        float mu = ts_space_->getMean(window_idx);
        float sigma = ts_space_->getStd(window_idx);

        float inv_sigma = (sigma > 1e-6f) ? (1.0f / sigma) : 0.0f;
        for (size_t i = 0; i < window_size_; ++i) {
            rep.push_back((raw_window[i] - mu) * inv_sigma);
        }

        int previous_level_pos = 0;

        for(int cur_lev = 1; cur_lev <= maxFixLevel_; cur_lev++){
            int previous_level_size = getDatasizeLevel(cur_lev-1);

            for(int i = 0; i < previous_level_size; i+=k_){
                float sum = 0;

                if(i+k_ > previous_level_size){     // This if part comes if the remainder is not divisible by k_. Otherwise same as else block

                    for(int j = i; j < previous_level_size; j++) sum += rep[previous_level_pos + j];
                    float var = float(sum) /float(previous_level_size-i);
                    rep.push_back(var);

                } else {      // This step is Piecewise Aggregate Approximation / PAA -> it calculates the higher level values for the current window
                    
                    for(int j = i; j < i + k_; j++){
                        sum += rep[previous_level_pos + j];
                    }                    
                    
                    float var = float(sum) / float(k_);
                    rep.push_back(var);
                }

            }

            previous_level_pos += previous_level_size;      // goes through all levels above 0
        }

        // save compressed levels in data_rep_memory + *idx*. Skip level 0 normalized window because memory would explode otherwise 
        if (data_rep_size_ > 0) { 
            memcpy(
                data_rep_memory_ + window_idx * data_rep_size_ * sizeof(float),
                rep.data() + getDatasizeLevel(0),
                data_rep_size_ * sizeof(float)
            );
        }   
        
        if (curlevel) {     // sets the memory for all links for the node if the node is higher than level 0
            linkLists_[window_idx] = (char *) malloc(size_links_per_element_ * curlevel + 1);
            if (linkLists_[window_idx] == nullptr)
                throw std::runtime_error("Not enough memory: addPoint failed to allocate linklist");
            memset(linkLists_[window_idx], 0, size_links_per_element_ * curlevel + 1);
        }

        int maxlevelcopy = maxlevel_;
        int currObj = enterpoint_node_;

        if ((signed)currObj != -1) {
            if (curlevel < maxlevelcopy) {

                dist_t curdist;

                for (int level = maxlevelcopy; level > curlevel; level--) {
                    
                    curdist = getDisByLevel(window_idx, currObj, level);
                    
                    bool changed = true;
                    while (changed) {
                        changed = false;
                        linklistsizeint *data;

                        data = get_linklist(currObj, level);
                        int size = getListCount(data);

                        tableint *datal = (tableint *) (data + 1);

                        for (int i = 0; i < size; i++) {
                            tableint cand = datal[i];
                            if (cand < 0 || cand > max_elements_){
                                std::cout << cand << " cand error";
                                throw std::runtime_error("cand error");
                            }
                            
                            dist_t d = getDisByLevel(window_idx, cand, level);

                            if (d < curdist) {
                                curdist = d;
                                currObj = cand;
                                changed = true;
                            }
                        }
                    }
                }
            }

            for (int level = std::min(curlevel, maxlevelcopy); level >= 0; level--) {
                if (level > maxlevelcopy || level < 0)  // possible?
                    throw std::runtime_error("Level error");

                std::priority_queue<std::pair<dist_t, tableint>, std::vector<std::pair<dist_t, tableint>>, CompareByFirst> top_candidates = searchBaseLayer(
                        currObj, window_idx, level);        // does a search and saves the closest values in a max-heap. Unique each level.

                currObj = mutuallyConnectNewElement(window_idx, top_candidates, level, false);
            }
        } else {
            // Do nothing for the first element
            enterpoint_node_ = window_idx;
            maxlevel_ = curlevel;
        }

        // Releasing lock for the maximum level
        if (curlevel > maxlevelcopy) {
            enterpoint_node_ = window_idx;
            maxlevel_ = curlevel;
        }

        /*
        if (window_idx == 90) std::cout << "pass 1" << std::endl;
        if (getDisByLevel(12, 12, 0) <= 0.0f) std::cout << "pass 2" << std::endl;
        if (getDisByLevel(0, 1, 0) == getDisByLevel(1, 0, 0)) std::cout << "pass 3" << std::endl;
        */
    }
};