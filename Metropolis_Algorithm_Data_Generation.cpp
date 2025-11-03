//include necessary libraries
#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <algorithm>
#include <chrono>
#include <fstream> 

//constants
const double J = 1.0;
const double k_b = 1.0;

//helper function: enforce periodic boundary conditions
inline std::pair<int, int> get_spin_neighbors(int spin_idx, int num_spins) {
    int left_spin_idx = spin_idx - 1;
    int right_spin_idx = spin_idx + 1;
    if (left_spin_idx < 0)
        left_spin_idx = num_spins - 1;
    if (right_spin_idx >= num_spins)
        right_spin_idx = 0;
    return {left_spin_idx, right_spin_idx};
}

//compute average magnetization for a given spin configuration
double calculate_avg_magnetization(const std::vector<int>& spin_array) {
    double sum = 0.0;
    for (auto s : spin_array)
        sum += s;
    return sum / spin_array.size();
}

//metropolis algorithm
std::pair<double, long long> run_metropolis_algo(double temp, double h_field,
                                                 int num_spins, long long config_threshold, std::mt19937 rng, 
                                                 std::uniform_real_distribution<double> uniform01, 
                                                 std::uniform_int_distribution<int> random_index,
                                                 bool track_magnetization = false){

    //initialize spin array with 50 spins up and 50 spins down paramagnetically (randomly) distributed
    std::vector<int> spin_array(num_spins);
    for (int i = 0; i < num_spins / 2; ++i) spin_array[i] = 1; //50 spins up
    for (int i = num_spins / 2; i < num_spins; ++i) spin_array[i] = -1; //50 spins down
    std::shuffle(spin_array.begin(), spin_array.end(), rng); //randomize the orientation of the spins

    //if user specifies to do so, track the magnetization as a function of successive configurations
    std::vector<double> tracked_mag_array;
    //initizalize a csv file to save the tracked magnetization data
    std::ofstream outfile("tracked_magnetization.csv");
    outfile << "configuration_number,avg_magnetization\n"; //header

    long long num_rejected_configs = 0;
    long long num_configs = 0;
    //keep looping until we have iterated through the threshold number of spin configurations                                  
    while (num_configs < config_threshold) {

        //pick a spin index at random, store its current value, and find its flipped value
        int idx_to_flip = random_index(rng);
        int spin_value = spin_array[idx_to_flip];
        int flipped_value = -spin_value;

        //get the nearest neightbors of the spin while enforcing periodic boundary conditions
        auto [left_idx, right_idx] = get_spin_neighbors(idx_to_flip, num_spins);

        //calculate the change in energy associated with flipping this spin
        double delta_e = 2.0 * (J * (spin_array[left_idx] + spin_array[right_idx]) + h_field) * spin_value;

        //if the change in energy is negative, flip the spin value 100% of the time
        if (delta_e < 0.0) {
            spin_array[idx_to_flip] = flipped_value;
        } 
        //otherwise, only flip the spin value p% of the time where p is an exponentially decaying probability
        else {
            double prob = std::exp(-delta_e / (k_b * temp));
            if (uniform01(rng) < prob) {
                spin_array[idx_to_flip] = flipped_value;
            } else {
                //keep track of how many configurations we end up rejecting
                num_rejected_configs++;
            }
        }

        //if keeping track of magnetization append to the csv file
        if (track_magnetization == true) {
            outfile << num_configs << "," << calculate_avg_magnetization(spin_array) << "\n";
        }

        //increment the total number of configurations we have iterated through
        num_configs++;
    }

    //once the algorithm is finished for a given h_field and temp, compute the final average magnetization
    double avg_mag = calculate_avg_magnetization(spin_array);
    //return the average magnetization and the number of rejected configurations
    return {avg_mag, num_rejected_configs};
}

int get_magnetization_data_for_one_temp(double temp, int num_spins, std::mt19937 rng, 
                                        std::uniform_real_distribution<double> uniform01,
                                        std::uniform_int_distribution<int> random_index,
                                        std::string output_file_name){

    //use this library to time your code
    using namespace std::chrono;

    //keep performing the metropolis algo for at least 1 million spin configurations
    long long config_threshold = 1000000; 

    //run over h = -2J to +2J in steps of 0.02J
    int num_h_points = 100;
    std::vector<double> avg_mag_array(2 * num_h_points + 1);
    std::vector<double> rejected_array(2 * num_h_points + 1);

    //time the performance for one given temperature 
    auto start = high_resolution_clock::now();

    //initizalize a csv file to save the result of one run indside of
    std::ofstream outfile(output_file_name);
    outfile << "h_field,avg_magnetization,rejected_configs\n"; //header

    //print incremental progress to the terminal
    std::cout << "----------------------------------------------------------------------\n"; 
    std::cout << "Starting up metropolis algorithm for temperature = " << temp << "\n";
    std::cout << "----------------------------------------------------------------------\n";

    //call the metropolis algorithm for each h value for a given temp
    //and store the output magnetization to an array and csv file
    int idx = 0;
    for (int increment = -num_h_points; increment <= num_h_points; ++increment) {

        //run algo for one h value
        double h = (2 * J * increment)/num_h_points;
        auto [avg_mag, num_rejections] = run_metropolis_algo(temp, h, num_spins, 
                                         config_threshold, rng, uniform01, random_index);
        avg_mag_array[idx] = avg_mag;
        rejected_array[idx] = num_rejections;
        
        //write output to csv file
        std::cout << "Finished at index " << increment << "\n";
        outfile << h << "," << avg_mag_array[idx] << "," << rejected_array[idx] << "\n";

        idx++;
    }

    //close the file
    outfile.close();

    auto end = high_resolution_clock::now();
    auto run_time = duration<double>(end - start).count();

    //print results to terminal
    std::cout << "Saved data to " << output_file_name << "\n";
    std::cout << "----------------------------------------------------------------------\n";
    std::cout << "Total time to complete " << (2 * num_h_points + 1) << " runs = " << run_time << " seconds\n";
    std::cout << "----------------------------------------------------------------------\n";
                                            
    return 0;
}

int get_threshold_performance_data(double temp, double h_field, int num_spins, std::mt19937 rng, 
                                        std::uniform_real_distribution<double> uniform01,
                                        std::uniform_int_distribution<int> random_index,
                                        std::string output_file_name){

    //initizalize a csv file to save the result of one run inside of
    std::ofstream outfile(output_file_name);
    outfile << "threshold,avg_magnetization,rejected_configs\n"; //header

    //print incremental progress to the terminal
    std::cout << "----------------------------------------------------------------------\n"; 
    std::cout << "Starting up performance analysis for temperature = " << temp << ", h_field = " << h_field << "\n";
    std::cout << "----------------------------------------------------------------------\n";
    
    //loop over thresholds from 10^0, 10^1, ..., 10^8 for a specfic temperature and h field
    for(int exponent = 0; exponent <= 8; ++exponent){
        long long threshold = std::pow(10,exponent);
        auto [avg_mag, num_rejections] = run_metropolis_algo(temp, h_field, num_spins, 
                                                             threshold, rng, uniform01, random_index);
        //write output to csv file
        std::cout << "Finished for threshold = " << threshold << "\n";
        outfile << threshold << "," << avg_mag << "," << num_rejections << "\n";
    }

    return 0;
}

int main() {

    //we will study 100 spin systems
    int num_spins = 100;
  
     //initilize random number generators outside of metropolis algorithm
    //since this is a very time consuming task and we can re-use them
    std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<double> uniform01(0.0, 1.0);
    std::uniform_int_distribution<int> random_index(0, num_spins - 1);

    //run the experiment for three different temperatures
    get_magnetization_data_for_one_temp(J/(2*k_b), num_spins, rng, uniform01, random_index, "avg_mag_1.csv");
    get_magnetization_data_for_one_temp(J/k_b, num_spins, rng, uniform01, random_index, "avg_mag_2.csv");
    get_magnetization_data_for_one_temp((2*J)/k_b, num_spins, rng, uniform01, random_index, "avg_mag_3.csv");

    //get data for M v.s. config_threshold for a given h and T from config_threshold = 10^0 to 10^8
    get_threshold_performance_data(J/k_b, 1*J, num_spins, rng, 
                                   uniform01,random_index, "performance_data.csv");

    //get data for M v.s. configuration number for threshold = 10^6 and a given h and T
    auto [avg_mag, num_rejections] = run_metropolis_algo(J/k_b, 1*J, num_spins, 
                                                         1000000, rng, uniform01, random_index, true);
    return 0;
}
