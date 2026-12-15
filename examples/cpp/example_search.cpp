#include "../../hnswlib/hnswlib.h"
#include "../../ts/TimeSeriesHNSW.h"
#include "../../ts/TimeSeriesSpace.h"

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
    

    // ------------------------------  STEP 2: Initial the index ------------------------------ 
    TimeSeriesHNSW<float>* ts_index = nullptr;
    hnswlib::HEDS<float>* alg_hnsw = nullptr;
    std::unique_ptr<TimeSeriesSpace> ts_space_ptr;

    // Initing index
    if (algo == "heds")
    {
        hnswlib::L2Space space(window_size);
        hnswlib::HEDS<float>* alg_hnsw;
    } 
    else if (algo == "ts_index")
    {
        ts_space_ptr = std::make_unique<TimeSeriesSpace>(data.data(), window_size, num_total_floats);
        ts_index = new TimeSeriesHNSW<float>(ts_space_ptr.get(), window_size, num_windows, M);
    } 
    else
    {
        throw std::runtime_error("algo is an unknown value.");
    }
    
    // ------------------------------  STEP 3: Build the index ------------------------------ 
    Performance per;
    Timer t;

    std::cout <<  "maxFixLevel_ : " <<  ts_index->maxFixLevel_ << " " << "rep_size: " << ts_index->data_rep_size_ << std::endl;
    std::cout << std::endl;

    t.restart();
    for(size_t i = 0; i < num_windows; ++i){
        if(algo == "ts_index"){
            std::cout << "Insert: " << i << std::endl;
            ts_index->addDataPoint(i);
        }   
    }

    /*
    auto test = ts_index->searchKnn(data.data() + 5, 10, 10);
    while (!test.empty()){
        std::cout << test.top().first << ", " << test.top().second << std::endl;
        test.pop();
    }
    */

    size_t temp = std::min<size_t>(num_windows, 100000);
    ts_index->buildShortcuts(temp);

    per.setTimeBuildindex(t.elapsed());

    std::string construction_res_path = "./results/" + dataset + "_" + algo +"_construction.txt";
    std::ofstream construction_res(construction_res_path);

    std::cout << "Build Index Time : " << per.getTimeBuildindex() << " [s]" << std::endl;
    construction_res << "Build Index Time : " << per.getTimeBuildindex() << " [s]" << std::endl;
    std::cout << "Preprocessing Time: " << per.getTimePreprocessing() << " [s]" << std::endl;
    construction_res << "Preprocessing Time: " << per.getTimePreprocessing() << " [s]" << std::endl;

    t.restart();
    //std::cout << "max Level: " << *std::max_element(alg_hnsw->element_levels_.begin(),alg_hnsw->element_levels_.end()) << " min Level: " << *std::min_element(alg_hnsw->element_levels_.begin(),alg_hnsw->element_levels_.end()) << " maxFix" << alg_hnsw->maxFixLevel_ << std::endl;
    if(algo == "heds"){
        //alg_hnsw->buildShortcuts(num_base);
    }
    per.setTimeShortcut(t.elapsed());

    /*
    // std::cout << "Tree height: " << alg_hnsw->maxlevel_ << std::endl;
    // std::cout << "Num of elements: " << num_base << std::endl;
    //std::cout << "Build shortcut time: " << per.getTimeShortcut() << std::endl;
    construction_res << "Levels of HNSW: " << alg_hnsw->maxlevel_ << std::endl;
    construction_res << "Build shortcut time: " << per.getTimeShortcut() << std::endl;
    //std::cout << "Memory cost: " << (alg_hnsw->indexFileSize(num_base))/ (1024.0 * 1024.0) << std::endl;
    construction_res << "Memory cost: " << (alg_hnsw->indexFileSize(num_base))/ (1024.0 * 1024.0) << std::endl;
    construction_res << "Memory cost of shortcuts: " << (alg_hnsw->Shortcuts.size_in_bytes()) << std::endl;
    construction_res.close();
    */
    // ------------------------------  STEP 3: Load the query and groundtruth ------------------------------
    /*
    std::string search_res_path = "./results/" + dataset + "_" + algo + "_"+std::to_string(K)+"_search.txt";
    std::ofstream search_res(search_res_path);

    alg_hnsw->resultsProcessing.assign(num_base * (alg_hnsw->maxlevel_+1),-1);
    for(int i = 0; i< num_windows; i++){
        alg_hnsw->addDataPoint(queryVectors[i], num_base+i, -1, per);

        Query query(num_base+i, K);
        std::cout << "query:" << i << std::endl;
        t.restart();
        std::priority_queue<std::pair<float, hnswlib::labeltype>> result;
        result = alg_hnsw->searchKnnShortcuts(query);
        query.setQueryTime(t.elapsed());
        query.setRecall(calculateRecall(i, K, result, groundtruth));

        std:: cout << " time: " << query.getQueryTime() << " Recall: " << query.getRecall()  << std::endl;
        //search_res << query.getQueryTime() << " " << query.getRecall() << " " << query.getNumofDis() << " " << query.getNumofDisBase() << " " << float(query.getNumofScanned()/query.getNumofDis()) << " " << query.getNumofLevelsSkip() << std::endl;
        //search_res << query.getQueryTime() << " " << query.getRecall() << " " << query.getNumofDis() << " " << query.getNumofDisBase() << " " << alg_hnsw->purneNumDis << " " << alg_hnsw->purneBaseNumDis <<" " << query.getNumofLevelsSkip()<<" " << float(query.getNumofScanned()/query.getNumofDis()) << std::endl;
        //search_res << query.getQueryTime() << " " << query.getRecall() << " " << query.getNumofDis() << " " << query.getNumofDisBase() << " " << alg_hnsw->purneNumDis << " " << alg_hnsw->purneBaseNumDis << std::endl;
        std::fill(alg_hnsw->resultsProcessing.begin(), alg_hnsw->resultsProcessing.end(),-1);
    }
    // search_res.close();

    clear_2d_array(queryVectors, num_windows);
    clear_2d_array(groundtruth, num_windows);
    clear_2d_array(data, num_base); 
    */
    
    //delete ts_index;
    return 0;
}