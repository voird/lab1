#include <iostream>
#include <vector>
#include <queue>
#include <random>
#include <algorithm>
#include <iomanip>
#include <fstream>
#include <string>
#include <ctime>

using namespace std;

//Глобальные системные часы
double system_clock = 0.0;

//Для корректоного отображения значений в эксель
string to_csv(double value) {
    string s = to_string(value);
    replace(s.begin(), s.end(), '.', ',');
    return s;
}

//Эрланг
double erlang_dist(int k, double lambda, mt19937& gen) {
    exponential_distribution<double> exp_dist(lambda);
    double sum = 0.0;
    for (int i = 0; i < k; i++)
        sum += exp_dist(gen);
    return sum;
}

// Для сохранения результатов
struct IterationResult {
    double p_loss;
    double p_idle;
    vector<double> idle_periods;
};

// Запуск процесса моделирования 
IterationResult run_experiment(int K, int k_erl, double lambda,
    double a, double b,
    mt19937& gen, bool debug)
{
    uniform_real_distribution<double> serv_dist(a, b);

    ofstream log;
    if (debug)
        log.open("simulation_debug.txt");

    system_clock = 0.0;

    const int num_cores = 5; // количество ядер
    const int buffer_size = 1;  // размер очереди

    int processed_tasks = 0;
    int total_arrivals = 0;
    int lost_tasks = 0;

    vector<double> cores_finish_time(num_cores, 0.0);
    queue<double> buffer;

    double total_idle_time = 0.0;
    double last_time = 0.0;

    vector<double> idle_periods;

    while (processed_tasks < K) {
        total_arrivals++;

        double inter_arrival = erlang_dist(k_erl, lambda, gen);
        system_clock += inter_arrival; // момент прихода новой заявки

        if (debug)
            log << "Время " << system_clock
            << " | Пришла задача #" << total_arrivals << endl;

        //фиксируем простой системы (когда все ядра свободны)
        double max_core_time =
            *max_element(cores_finish_time.begin(),
                cores_finish_time.end());

        if (system_clock > max_core_time) {
            double idle_len =
                system_clock - max(max_core_time, last_time);

            if (idle_len > 0) {
                total_idle_time += idle_len;
                idle_periods.push_back(idle_len);

                if (debug)
                    log << "  [ПРОСТОЙ] "
                    << idle_len << endl; // интервал простоя системы
            }
        }

        //сначала обслуживаем буфер
        for (int i = 0; i < num_cores; i++) {
            if (!buffer.empty() &&
                cores_finish_time[i] <= system_clock)
            {
                double arrival = buffer.front();
                buffer.pop();

                double start =
                    max(cores_finish_time[i], arrival);

                double service = serv_dist(gen);

                cores_finish_time[i] =
                    start + service;

                processed_tasks++;

                if (debug)
                    log << "  [Буфер] Ядро "
                    << i
                    << " до "
                    << cores_finish_time[i]
                    << endl;

                if (processed_tasks >= K)
                    break;
            }
        }

        if (processed_tasks >= K)
            break;

        //новая задача на свободное ядро
        bool assigned = false;

        for (int i = 0; i < num_cores; i++) {
            if (cores_finish_time[i] <= system_clock) {
                double service = serv_dist(gen);

                cores_finish_time[i] =
                    system_clock + service;

                processed_tasks++;
                assigned = true;

                if (debug)
                    log << "  [Ядро] "
                    << i
                    << " до "
                    << cores_finish_time[i]
                    << endl;

                break;
            }
        }

        //если занято
        if (!assigned) {
            if ((int)buffer.size() < buffer_size) {
                buffer.push(system_clock);

                if (debug)
                    log << "  [Очередь]" << endl; // постановка в очередь
            }
            else {
                lost_tasks++;

                if (debug)
                    log << "  [-]" << endl; // потеря заявки
            }
        }

        last_time = system_clock;
    }

    if (debug)
        log.close();

    return {
        (double)lost_tasks / total_arrivals,
        total_idle_time / system_clock,
        idle_periods
    };
}

int main() {
    setlocale(LC_ALL, "Russian");

    int k_erl, K;
    double lambda, a, b;

    const int M = 10000; // число экспериментов

    mt19937 gen(time(0)); // генератор случайных чисел

    cout << "Модель: 5 ядер, буфер 1" << endl;

    k_erl = 3; // порядок распределения Эрланга

    cout << "l: ";
    cin >> lambda;

    cout << "a и b: ";
    cin >> a >> b;

    cout << "K: ";
    cin >> K;

    //проверка стационарности
    double m_tau = (double)k_erl / lambda;  // средний интервал прихода
    double m_sigma = (a + b) / 2.0; // среднее время обслуживания
    double rho = m_sigma / (5.0 * m_tau);  // коэффициент загрузки системы

    cout << fixed << setprecision(4);
    cout << "\nконтроль стационарного режима = " << rho << endl;

    if (rho >= 1.0) {
        cout << "Система нестационарна!" << endl;
        return 1; // завершение, если система перегружена
    }

    cout << "Система стационарна\n" << endl;

    run_experiment(K, k_erl, lambda, a, b, gen, true); // Один запуск моделирования С ДЕБАГ файлом и заданной лямбдой
    // Исследование по лямбде
    ofstream f1("lambda.csv");
    f1 << "Lambda;Avg_Ploss;Avg_Pidle\n";

    for (int i = -10; i <= 10; i++) {
        double cur_lambda = lambda + i * 0.5; // изменение λ вокруг базового

        if (cur_lambda <= 0.1)
            continue; // если некорректное значение

        double sum_loss = 0.0;
        double sum_idle = 0.0;

        for (int m = 0; m < M; m++) { // Здесь запускается цикл с 10000 экспериментными вычислениями, в файл записывается усредненные значения
            auto res =
                run_experiment(K, k_erl,
                    cur_lambda,
                    a, b, gen, false); 

            sum_loss += res.p_loss;
            sum_idle += res.p_idle;
        }

        f1 << to_csv(cur_lambda) << ";" // Записываем данные
            << to_csv(sum_loss / M) << ";"
            << to_csv(sum_idle / M) << "\n";

        cout << "Lambda " << cur_lambda
            << " готово\n";
    }

    f1.close();
    // Исследование по [a,b]
    ofstream f2("spread.csv");
    f2 << "Spread;Avg_Ploss;Avg_Pidle\n";

    double base_delta = (b - a) / 2.0; //разброс
    double step = (base_delta == 0)
        ? 0.1
        : base_delta / 10.0; // шаг изменения разброса

    for (int i = -10; i <= 10; i++) {
        double delta = base_delta + i * step; // текущий разброс
        if (delta < 0) delta = 0;

        double cur_a = m_sigma - delta;
        double cur_b = m_sigma + delta;

        if (cur_a < 0) {
            cur_a = 0;
            cur_b = m_sigma * 2; // здесь происходит корректировка границ
        }

        double sum_loss = 0.0;
        double sum_idle = 0.0;

        for (int m = 0; m < M; m++) { // запуск экспериментных вычислений
            auto res =
                run_experiment(K, k_erl,
                    lambda,
                    cur_a, cur_b,
                    gen, false);

            sum_loss += res.p_loss;
            sum_idle += res.p_idle;
        }

        f2 << to_csv(cur_b - cur_a) << ";"
            << to_csv(sum_loss / M) << ";"
            << to_csv(sum_idle / M) << "\n";
    }

    f2.close();
    // Исследование Pidle(x)
    ofstream f3("Pidle.csv");
    f3 << "x;Pidle(x)\n";

    vector<double> all_idle;

    for (int m = 0; m < M; m++) {
        auto res =
            run_experiment(K, k_erl, // запуск экспериментных вычислений
                lambda,
                a, b,
                gen, false);

        for (double t : res.idle_periods)
            all_idle.push_back(t); // сбор всех периодов простоя
    }

    sort(all_idle.begin(), all_idle.end()); // сортировка

    if (!all_idle.empty()) {
        double max_x = all_idle.back();
        int N = 30;  // количество точек функции распределения


        for (int i = 0; i <= N; i++) {
            double x = max_x * i / N;

            int count =
                upper_bound(all_idle.begin(),
                    all_idle.end(),
                    x)
                - all_idle.begin(); // число значений <= x

            double p =
                (double)count / all_idle.size();

            f3 << to_csv(x) << ";"
                << to_csv(p) << "\n";
        }
    }

    f3.close();

    cout << "\nГотово!\n";
    cout << "Файлы:\n";
    cout << "lambda.csv\n";
    cout << "spread.csv\n";
    cout << "Pidle.csv\n";

    return 0;
}
