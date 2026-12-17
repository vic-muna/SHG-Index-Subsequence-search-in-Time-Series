#include "../../hnswlib/hnswlib.h"
#include "../../ts/TimeSeriesHNSW.h"
#include "../../ts/TimeSeriesSpace.h"
#include "../../metrics.h"

int main(int argc, char** argv) {


    // ------------------------------  STEP 1: Loading the data ------------------------------  
    int dim = -1;               // Dimension of the elements
    int num_base = -1;   // Maximum number of elements, should be known beforehand
    int M = 48;                 // Tightly connected with internal dimensionality of the data
                                // strongly affects the memory consumption
    int ef_construction = 80;  // Controls index search speed/build speed tradeoff

    std::string algo(argv[1]);
    std::string dataset(argv[2]);
    int K = std::stoi(argv[3]);
    int window_size = std::stoi(argv[4]);       // For TimeSeries specifically

    std::string file = "./" + dataset + "/" + dataset +".data_new";
    std::ifstream loadin(file.c_str(), std::ios::binary);
    while (!loadin) 
    {
        printf("Fail to find data file!\n");
        exit(0);
    }

    unsigned int header[3] = {};
    loadin.read(reinterpret_cast<char*>(header), sizeof(header));

    size_t num_total_floats = header[2];
    
    if (num_total_floats < window_size) 
    {
        throw std::runtime_error("Window size is larger than the number of values.");
    }
    int num_windows = num_total_floats - window_size + 1;

    std::vector<float> data(num_total_floats);
    loadin.read(reinterpret_cast<char*>(data.data()), num_total_floats * sizeof(float));

    if (!loadin)
    {
        throw std::runtime_error("Error while reading the bin!");
    }
    

    Performance per;
    Timer t;

    // ------------------------------  STEP 2: Initial the index (Preprocessing) ------------------------------
    TimeSeriesHNSW<float>* ts_index = nullptr;
    hnswlib::HEDS<float>* alg_hnsw = nullptr;
    std::unique_ptr<TimeSeriesSpace> ts_space_ptr;

    t.restart();
    if (algo == "heds") {
        hnswlib::L2Space space(window_size);
    } else if (algo == "ts_index") {
        // TimeSeriesSpace precomputes means_ and stds_ for all windows -> Preprocessing time
        ts_space_ptr = std::make_unique<TimeSeriesSpace>(data.data(), window_size, num_total_floats);
        ts_index = new TimeSeriesHNSW<float>(ts_space_ptr.get(), window_size, num_windows, M);
    } else {
        throw std::runtime_error("algo is an unknown value.");
    }
    double preprocessing_time = t.elapsed();

    std::cout << "maxFixLevel_ : " << ts_index->maxFixLevel_
              << " rep_size: " << ts_index->data_rep_size_ << std::endl;

    // ------------------------------  STEP 3: Build the index (Insertion) ------------------------------
    t.restart();
    for (size_t i = 0; i < num_windows; ++i) {
        if (algo == "ts_index") {
            ts_index->addDataPoint(i);
        }
    }
    double build_index_time = t.elapsed();

    // ------------------------------  STEP 4: Build shortcuts ------------------------------
    t.restart();
    if (algo == "ts_index") {
        size_t temp = std::min<size_t>(num_windows, 100000);
        ts_index->buildShortcuts(temp);
    }
    double build_shortcuts_time = t.elapsed();

    // ------------------------------  STEP 5: Log results ------------------------------
    std::string construction_res_path = "./results/" + dataset + "_" + algo + "_construction.txt";
    std::ofstream construction_res(construction_res_path);

    std::cout << "Preprocessing Time: " << preprocessing_time << " [s]" << std::endl;
    construction_res << "Preprocessing Time: " << preprocessing_time << " [s]" << std::endl;
    std::cout << "Build Index Time : " << build_index_time << " [s]" << std::endl;
    construction_res << "Build Index Time : " << build_index_time << " [s]" << std::endl;
    std::cout << "Build shortcut time: " << build_shortcuts_time << " [s]" << std::endl;
    construction_res << "Build shortcut time: " << build_shortcuts_time << " [s]" << std::endl;

    std::cout << "Levels of HNSW: " << ts_index->maxlevel_ << std::endl;
    std::cout << "Num of elements: " << num_windows << std::endl;
    std::cout << "Memory cost of shortcuts: " << ts_index->Shortcuts.size_in_bytes() << " [bytes]" << std::endl;

    construction_res << "Levels of HNSW: " << ts_index->maxlevel_ << std::endl;
    // Only uncomment the next line if your index class implements indexFileSize()
    // construction_res << "Memory cost: " << (ts_index->indexFileSize(num_windows)) / (1024.0 * 1024.0) << " [MB]" << std::endl;
    construction_res << "Memory cost of shortcuts: " << ts_index->Shortcuts.size_in_bytes() << " [bytes]" << std::endl;
    construction_res.close();

    // ------------------------------  STEP 6: Self-query test (untimed) ------------------------------
    auto test = ts_index->searchKnnShortcuts(data.data() + 5, 10, 10);
    while (!test.empty()) {
        std::cout << test.top().first << ", " << test.top().second << std::endl;
        test.pop();
    }
    // ------------------------------  STEP 7: Query Benchmark ------------------------------
    std::string search_res_path = "./results/" + dataset + "_" + algo + "_" + std::to_string(K) + "_search.txt";
    std::ofstream search_res(search_res_path);
    search_res << "query_id time_s recall\n";

    size_t num_queries = std::min<size_t>(num_windows, 1000); // cap for quick test runs, or use query_vectors.size()
    double total_time = 0.0;
    double total_recall = 0.0;

    auto groundtruth = computeGroundTruth<hnswlib::tableint>(*ts_space_ptr, data.data(), num_windows, num_queries, K);

    for (size_t i = 0; i < num_queries; ++i) {
        const float* q_ptr = data.data() + i; // replace with query_vectors[i].data() when using separate queries

        t.restart();
        auto result = ts_index->searchKnnShortcuts(q_ptr, K, ef_construction);
        double q_time = t.elapsed();

        double recall = calculateRecall(i, K, result, groundtruth);
        total_time += q_time;
        total_recall += recall;

        search_res << i << " " << q_time << " " << recall << "\n";
    }
    search_res.close();

    std::cout << "Avg Query Time: " << (total_time / num_queries) << " [s]" << std::endl;
    std::cout << "Avg Recall@" << K << ": " << (total_recall / num_queries) << std::endl;

    // ------------------------------  STEP 8: Cleanup ------------------------------
    delete ts_index;
    return 0;
}