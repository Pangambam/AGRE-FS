%% ========================================================================
% MASTER EXPERIMENT SCRIPT - PARALLEL
% Comparative Analysis of Phi-RFE vs 7 Benchmark Algorithms
% =========================================================================

clear; clc; close all;
addpath(genpath(fileparts(mfilename('fullpath'))));
rng(42);

fprintf('============================================================\n');
fprintf('  PHI-RFE: Golden Ratio Feature Selection\n');
fprintf('  Comparative Analysis on Benchmarks\n');
fprintf('============================================================\n\n');

%% ========================== 1. CONFIGURATION ===========================

RANKING_CLASSIFIER = 'linear_svm';
EVAL_CLASSIFIER    = 'rbf_svm';

% --- Dataset Configuration ---
dataset_names = {
    %'arcene', 'arrhythmia', 'breast_cancer', 'creditapproval', 'gisette', ...
    %'ionosphere', 'Isolet', 
    'liver', %'madelon', 'mushroom', ...
    %'qsar', 'sonar', 'spambase', 
    'wine'
};

num_datasets = length(dataset_names);
algorithms = {'Phi-RFE', 'RFE', 'Lasso', 'mRMR', 'ReliefF', 'GA', 'PSO', 'DT'};
num_algorithms = length(algorithms);

%% ========================== 2. PRE-ALLOCATE RESULT ARRAYS =============

% All arrays are simple vectors (NOT structures) - required for parfor
Phi_RFE_Acc = NaN(num_datasets, 1);
Phi_RFE_Prec = NaN(num_datasets, 1);
Phi_RFE_Rec = NaN(num_datasets, 1);
Phi_RFE_F1 = NaN(num_datasets, 1);
Phi_RFE_Time = NaN(num_datasets, 1);
Phi_RFE_NumFeat = NaN(num_datasets, 1);

RFE_Acc = NaN(num_datasets, 1);
RFE_Prec = NaN(num_datasets, 1);
RFE_Rec = NaN(num_datasets, 1);
RFE_F1 = NaN(num_datasets, 1);
RFE_Time = NaN(num_datasets, 1);
RFE_NumFeat = NaN(num_datasets, 1);

Lasso_Acc = NaN(num_datasets, 1);
Lasso_Prec = NaN(num_datasets, 1);
Lasso_Rec = NaN(num_datasets, 1);
Lasso_F1 = NaN(num_datasets, 1);
Lasso_Time = NaN(num_datasets, 1);
Lasso_NumFeat = NaN(num_datasets, 1);

mRMR_Acc = NaN(num_datasets, 1);
mRMR_Prec = NaN(num_datasets, 1);
mRMR_Rec = NaN(num_datasets, 1);
mRMR_F1 = NaN(num_datasets, 1);
mRMR_Time = NaN(num_datasets, 1);
mRMR_NumFeat = NaN(num_datasets, 1);

ReliefF_Acc = NaN(num_datasets, 1);
ReliefF_Prec = NaN(num_datasets, 1);
ReliefF_Rec = NaN(num_datasets, 1);
ReliefF_F1 = NaN(num_datasets, 1);
ReliefF_Time = NaN(num_datasets, 1);
ReliefF_NumFeat = NaN(num_datasets, 1);

GA_Acc = NaN(num_datasets, 1);
GA_Prec = NaN(num_datasets, 1);
GA_Rec = NaN(num_datasets, 1);
GA_F1 = NaN(num_datasets, 1);
GA_Time = NaN(num_datasets, 1);
GA_NumFeat = NaN(num_datasets, 1);

PSO_Acc = NaN(num_datasets, 1);
PSO_Prec = NaN(num_datasets, 1);
PSO_Rec = NaN(num_datasets, 1);
PSO_F1 = NaN(num_datasets, 1);
PSO_Time = NaN(num_datasets, 1);
PSO_NumFeat = NaN(num_datasets, 1);

DT_Acc = NaN(num_datasets, 1);
DT_Prec = NaN(num_datasets, 1);
DT_Rec = NaN(num_datasets, 1);
DT_F1 = NaN(num_datasets, 1);
DT_Time = NaN(num_datasets, 1);
DT_NumFeat = NaN(num_datasets, 1);

%% ========================== 3. SET UP PARALLEL POOL =====================

% CRITICAL: Use only 4 workers for stable memory usage on 16GB RAM
%try
%    pool = gcp('nocreate');
%    if isempty(pool)
%        parpool('local', 4); 
%        fprintf('Parallel pool opened with 4 workers.\n\n');
%    else
%        fprintf('Using existing parallel pool.\n\n');
%    end
%catch
%    warning('Parallel Computing Toolbox not available. Running sequentially.');
%end

%% ========================== 4. MAIN EXPERIMENT LOOP (PARFOR) ============

for i = 1:num_datasets
    
    % --- Local copies for parfor (to avoid classification issues) ---
    ds_name = dataset_names{i};
    
    fprintf('\n========================================\n');
    fprintf('Dataset %d/%d: %s\n', i, num_datasets, ds_name);
    fprintf('========================================\n');
    
    % --- Load Data ---
    try
        data = load(['Data/', ds_name, '.mat']);
        X_local = data.X;
        y_local = data.y;
    catch
        warning('Could not load Data/%s.mat. Skipping...', ds_name);
        continue;
    end
    
    % --- Standardize ---
    X_local = zscore(X_local);
    if size(y_local, 1) < size(y_local, 2)
        y_local = y_local';
    end
    if min(y_local) == 0
        y_local = y_local + 1;
    end
    
    num_features = size(X_local, 2);
    
    % --- 4.1 Phi-RFE (No Plotting) ---
    fprintf('  Running Phi-RFE...\n');
    tic;
    [opt_feat_phi, ~, ~] = phi_rfe(X_local, y_local, RANKING_CLASSIFIER, false);
    time_phi = toc;
    [acc_phi, prec_phi, rec_phi, f1_phi] = evaluate_classifier(X_local(:, opt_feat_phi), y_local, EVAL_CLASSIFIER);
    
    Phi_RFE_Acc(i) = acc_phi;
    Phi_RFE_Prec(i) = prec_phi;
    Phi_RFE_Rec(i) = rec_phi;
    Phi_RFE_F1(i) = f1_phi;
    Phi_RFE_Time(i) = time_phi;
    Phi_RFE_NumFeat(i) = length(opt_feat_phi);
    fprintf('     Acc: %.4f, Prec: %.4f, Rec: %.4f, F1: %.4f, Time: %.2f sec, Feat: %d\n', ...
            acc_phi, prec_phi, rec_phi, f1_phi, time_phi, length(opt_feat_phi));
    
    % --- 4.2 Standard RFE (Only if features <= 1000) ---
    if num_features <= 1000
        fprintf('  Running Standard RFE...\n');
        tic;
        [opt_feat_rfe, ~] = standard_rfe(X_local, y_local, RANKING_CLASSIFIER);
        time_rfe = toc;
        [acc_rfe, prec_rfe, rec_rfe, f1_rfe] = evaluate_classifier(X_local(:, opt_feat_rfe), y_local, EVAL_CLASSIFIER);
        
        RFE_Acc(i) = acc_rfe;
        RFE_Prec(i) = prec_rfe;
        RFE_Rec(i) = rec_rfe;
        RFE_F1(i) = f1_rfe;
        RFE_Time(i) = time_rfe;
        RFE_NumFeat(i) = length(opt_feat_rfe);
        fprintf('     Acc: %.4f, Prec: %.4f, Rec: %.4f, F1: %.4f, Time: %.2f sec, Feat: %d\n', ...
                acc_rfe, prec_rfe, rec_rfe, f1_rfe, time_rfe, length(opt_feat_rfe));
    else
        fprintf('Skipping Standard RFE (>500 features)\n');
    end
    
    % --- 4.3 Lasso ---
    fprintf('  Running Lasso...\n');
    tic;
    [opt_feat_lasso, ~] = lasso_fs(X_local, y_local);
    time_lasso = toc;
    [acc_lasso, prec_lasso, rec_lasso, f1_lasso] = evaluate_classifier(X_local(:, opt_feat_lasso), y_local, EVAL_CLASSIFIER);
    
    Lasso_Acc(i) = acc_lasso;
    Lasso_Prec(i) = prec_lasso;
    Lasso_Rec(i) = rec_lasso;
    Lasso_F1(i) = f1_lasso;
    Lasso_Time(i) = time_lasso;
    Lasso_NumFeat(i) = length(opt_feat_lasso);
    fprintf('     Acc: %.4f, Prec: %.4f, Rec: %.4f, F1: %.4f, Time: %.2f sec, Feat: %d\n', ...
            acc_lasso, prec_lasso, rec_lasso, f1_lasso, time_lasso, length(opt_feat_lasso));
    
    % --- 4.4 mRMR ---
    fprintf('  Running mRMR...\n');
    tic;
    [opt_feat_mrmr, ~] = mrmr_fs(X_local, y_local);
    time_mrmr = toc;
    [acc_mrmr, prec_mrmr, rec_mrmr, f1_mrmr] = evaluate_classifier(X_local(:, opt_feat_mrmr), y_local, EVAL_CLASSIFIER);
    
    mRMR_Acc(i) = acc_mrmr;
    mRMR_Prec(i) = prec_mrmr;
    mRMR_Rec(i) = rec_mrmr;
    mRMR_F1(i) = f1_mrmr;
    mRMR_Time(i) = time_mrmr;
    mRMR_NumFeat(i) = length(opt_feat_mrmr);
    fprintf('     Acc: %.4f, Prec: %.4f, Rec: %.4f, F1: %.4f, Time: %.2f sec, Feat: %d\n', ...
            acc_mrmr, prec_mrmr, rec_mrmr, f1_mrmr, time_mrmr, length(opt_feat_mrmr));
    
    % --- 4.5 ReliefF ---
    fprintf('  Running ReliefF...\n');
    tic;
    [opt_feat_relief, ~] = relieff_fs(X_local, y_local);
    time_relief = toc;
    [acc_relief, prec_relief, rec_relief, f1_relief] = evaluate_classifier(X_local(:, opt_feat_relief), y_local, EVAL_CLASSIFIER);
    
    ReliefF_Acc(i) = acc_relief;
    ReliefF_Prec(i) = prec_relief;
    ReliefF_Rec(i) = rec_relief;
    ReliefF_F1(i) = f1_relief;
    ReliefF_Time(i) = time_relief;
    ReliefF_NumFeat(i) = length(opt_feat_relief);
    fprintf('     Acc: %.4f, Prec: %.4f, Rec: %.4f, F1: %.4f, Time: %.2f sec, Feat: %d\n', ...
            acc_relief, prec_relief, rec_relief, f1_relief, time_relief, length(opt_feat_relief));
    
    % --- 4.6 Genetic Algorithm (Only if features <= 1000) ---
    if num_features <= 1000
        fprintf('  Running Genetic Algorithm...\n');
        tic;
        [opt_feat_ga, ~] = ga_fs(X_local, y_local);
        time_ga = toc;
        [acc_ga, prec_ga, rec_ga, f1_ga] = evaluate_classifier(X_local(:, opt_feat_ga), y_local, EVAL_CLASSIFIER);
        
        GA_Acc(i) = acc_ga;
        GA_Prec(i) = prec_ga;
        GA_Rec(i) = rec_ga;
        GA_F1(i) = f1_ga;
        GA_Time(i) = time_ga;
        GA_NumFeat(i) = length(opt_feat_ga);
        fprintf('     Acc: %.4f, Prec: %.4f, Rec: %.4f, F1: %.4f, Time: %.2f sec, Feat: %d\n', ...
                acc_ga, prec_ga, rec_ga, f1_ga, time_ga, length(opt_feat_ga));
    else
        fprintf('Skipping GA (>250 features)\n');
    end
    
    % --- 4.7 PSO (Only if features <= 100) ---
    if num_features <= 1000
        fprintf('  Running PSO...\n');
        tic;
        [opt_feat_pso, ~] = pso_fs(X_local, y_local);
        time_pso = toc;
        [acc_pso, prec_pso, rec_pso, f1_pso] = evaluate_classifier(X_local(:, opt_feat_pso), y_local, EVAL_CLASSIFIER);
        
        PSO_Acc(i) = acc_pso;
        PSO_Prec(i) = prec_pso;
        PSO_Rec(i) = rec_pso;
        PSO_F1(i) = f1_pso;
        PSO_Time(i) = time_pso;
        PSO_NumFeat(i) = length(opt_feat_pso);
        fprintf('     Acc: %.4f, Prec: %.4f, Rec: %.4f, F1: %.4f, Time: %.2f sec, Feat: %d\n', ...
                acc_pso, prec_pso, rec_pso, f1_pso, time_pso, length(opt_feat_pso));
    else
        fprintf('Skipping PSO (>250 features)\n');
    end
    
    % --- 4.8 Decision Tree ---
    fprintf('  Running Decision Tree...\n');
    tic;
    [opt_feat_dt, ~] = dt_fs(X_local, y_local);
    time_dt = toc;
    [acc_dt, prec_dt, rec_dt, f1_dt] = evaluate_classifier(X_local(:, opt_feat_dt), y_local, EVAL_CLASSIFIER);
    
    DT_Acc(i) = acc_dt;
    DT_Prec(i) = prec_dt;
    DT_Rec(i) = rec_dt;
    DT_F1(i) = f1_dt;
    DT_Time(i) = time_dt;
    DT_NumFeat(i) = length(opt_feat_dt);
    fprintf('     Acc: %.4f, Prec: %.4f, Rec: %.4f, F1: %.4f, Time: %.2f sec, Feat: %d\n', ...
            acc_dt, prec_dt, rec_dt, f1_dt, time_dt, length(opt_feat_dt));
    
end

%% ========================== 5. REBUILD RESULTS STRUCTURE ================

% --- Ensure all fields have the same length ---
num_datasets = length(dataset_names);

% --- Create Results structure with consistent field lengths ---
Results = struct();

% Dataset names (must be a column cell array)
if iscell(dataset_names) && size(dataset_names, 1) == 1
    Results.Dataset = dataset_names';
else
    Results.Dataset = dataset_names(:);
end

% --- Helper function to ensure consistent vector lengths ---
function vec = ensure_length(vec, expected_len)
    if length(vec) < expected_len
        vec(end+1:expected_len) = NaN;
    elseif length(vec) > expected_len
        vec = vec(1:expected_len);
    end
end

% --- Add all result fields with consistent length ---
% Phi-RFE
Results.Phi_RFE_Acc = ensure_length(Phi_RFE_Acc, num_datasets);
Results.Phi_RFE_Prec = ensure_length(Phi_RFE_Prec, num_datasets);
Results.Phi_RFE_Rec = ensure_length(Phi_RFE_Rec, num_datasets);
Results.Phi_RFE_F1 = ensure_length(Phi_RFE_F1, num_datasets);
Results.Phi_RFE_Time = ensure_length(Phi_RFE_Time, num_datasets);
Results.Phi_RFE_NumFeat = ensure_length(Phi_RFE_NumFeat, num_datasets);

% RFE
Results.RFE_Acc = ensure_length(RFE_Acc, num_datasets);
Results.RFE_Prec = ensure_length(RFE_Prec, num_datasets);
Results.RFE_Rec = ensure_length(RFE_Rec, num_datasets);
Results.RFE_F1 = ensure_length(RFE_F1, num_datasets);
Results.RFE_Time = ensure_length(RFE_Time, num_datasets);
Results.RFE_NumFeat = ensure_length(RFE_NumFeat, num_datasets);

% Lasso
Results.Lasso_Acc = ensure_length(Lasso_Acc, num_datasets);
Results.Lasso_Prec = ensure_length(Lasso_Prec, num_datasets);
Results.Lasso_Rec = ensure_length(Lasso_Rec, num_datasets);
Results.Lasso_F1 = ensure_length(Lasso_F1, num_datasets);
Results.Lasso_Time = ensure_length(Lasso_Time, num_datasets);
Results.Lasso_NumFeat = ensure_length(Lasso_NumFeat, num_datasets);

% mRMR
Results.mRMR_Acc = ensure_length(mRMR_Acc, num_datasets);
Results.mRMR_Prec = ensure_length(mRMR_Prec, num_datasets);
Results.mRMR_Rec = ensure_length(mRMR_Rec, num_datasets);
Results.mRMR_F1 = ensure_length(mRMR_F1, num_datasets);
Results.mRMR_Time = ensure_length(mRMR_Time, num_datasets);
Results.mRMR_NumFeat = ensure_length(mRMR_NumFeat, num_datasets);

% ReliefF
Results.ReliefF_Acc = ensure_length(ReliefF_Acc, num_datasets);
Results.ReliefF_Prec = ensure_length(ReliefF_Prec, num_datasets);
Results.ReliefF_Rec = ensure_length(ReliefF_Rec, num_datasets);
Results.ReliefF_F1 = ensure_length(ReliefF_F1, num_datasets);
Results.ReliefF_Time = ensure_length(ReliefF_Time, num_datasets);
Results.ReliefF_NumFeat = ensure_length(ReliefF_NumFeat, num_datasets);

% GA
Results.GA_Acc = ensure_length(GA_Acc, num_datasets);
Results.GA_Prec = ensure_length(GA_Prec, num_datasets);
Results.GA_Rec = ensure_length(GA_Rec, num_datasets);
Results.GA_F1 = ensure_length(GA_F1, num_datasets);
Results.GA_Time = ensure_length(GA_Time, num_datasets);
Results.GA_NumFeat = ensure_length(GA_NumFeat, num_datasets);

% PSO
Results.PSO_Acc = ensure_length(PSO_Acc, num_datasets);
Results.PSO_Prec = ensure_length(PSO_Prec, num_datasets);
Results.PSO_Rec = ensure_length(PSO_Rec, num_datasets);
Results.PSO_F1 = ensure_length(PSO_F1, num_datasets);
Results.PSO_Time = ensure_length(PSO_Time, num_datasets);
Results.PSO_NumFeat = ensure_length(PSO_NumFeat, num_datasets);

% DT
Results.DT_Acc = ensure_length(DT_Acc, num_datasets);
Results.DT_Prec = ensure_length(DT_Prec, num_datasets);
Results.DT_Rec = ensure_length(DT_Rec, num_datasets);
Results.DT_F1 = ensure_length(DT_F1, num_datasets);
Results.DT_Time = ensure_length(DT_Time, num_datasets);
Results.DT_NumFeat = ensure_length(DT_NumFeat, num_datasets);

%% ========================== 6. SAVE RESULTS =============================

% --- Convert to table ---
try
    ResultsTable = struct2table(Results);
catch
    % Fallback: Use array2table if struct2table fails
    fprintf('struct2table failed. Using fallback method.\n');
    % Create table manually
    ResultsTable = table(Results.Dataset, ...
        Results.Phi_RFE_Acc, Results.Phi_RFE_Prec, Results.Phi_RFE_Rec, Results.Phi_RFE_F1, ...
        Results.Phi_RFE_Time, Results.Phi_RFE_NumFeat, ...
        Results.RFE_Acc, Results.RFE_Prec, Results.RFE_Rec, Results.RFE_F1, ...
        Results.RFE_Time, Results.RFE_NumFeat, ...
        Results.Lasso_Acc, Results.Lasso_Prec, Results.Lasso_Rec, Results.Lasso_F1, ...
        Results.Lasso_Time, Results.Lasso_NumFeat, ...
        Results.mRMR_Acc, Results.mRMR_Prec, Results.mRMR_Rec, Results.mRMR_F1, ...
        Results.mRMR_Time, Results.mRMR_NumFeat, ...
        Results.ReliefF_Acc, Results.ReliefF_Prec, Results.ReliefF_Rec, Results.ReliefF_F1, ...
        Results.ReliefF_Time, Results.ReliefF_NumFeat, ...
        Results.GA_Acc, Results.GA_Prec, Results.GA_Rec, Results.GA_F1, ...
        Results.GA_Time, Results.GA_NumFeat, ...
        Results.PSO_Acc, Results.PSO_Prec, Results.PSO_Rec, Results.PSO_F1, ...
        Results.PSO_Time, Results.PSO_NumFeat, ...
        Results.DT_Acc, Results.DT_Prec, Results.DT_Rec, Results.DT_F1, ...
        Results.DT_Time, Results.DT_NumFeat, ...
        'VariableNames', {'Dataset', 'Phi_RFE_Acc', 'Phi_RFE_Prec', 'Phi_RFE_Rec', 'Phi_RFE_F1', ...
        'Phi_RFE_Time', 'Phi_RFE_NumFeat', ...
        'RFE_Acc', 'RFE_Prec', 'RFE_Rec', 'RFE_F1', ...
        'RFE_Time', 'RFE_NumFeat', ...
        'Lasso_Acc', 'Lasso_Prec', 'Lasso_Rec', 'Lasso_F1', ...
        'Lasso_Time', 'Lasso_NumFeat', ...
        'mRMR_Acc', 'mRMR_Prec', 'mRMR_Rec', 'mRMR_F1', ...
        'mRMR_Time', 'mRMR_NumFeat', ...
        'ReliefF_Acc', 'ReliefF_Prec', 'ReliefF_Rec', 'ReliefF_F1', ...
        'ReliefF_Time', 'ReliefF_NumFeat', ...
        'GA_Acc', 'GA_Prec', 'GA_Rec', 'GA_F1', ...
        'GA_Time', 'GA_NumFeat', ...
        'PSO_Acc', 'PSO_Prec', 'PSO_Rec', 'PSO_F1', ...
        'PSO_Time', 'PSO_NumFeat', ...
        'DT_Acc', 'DT_Prec', 'DT_Rec', 'DT_F1', ...
        'DT_Time', 'DT_NumFeat'});
end

% --- Write to CSV ---
writetable(ResultsTable, 'comparison_results.csv');
save('comparison_results.mat', 'Results', 'dataset_names');

fprintf('\n============================================================\n');
fprintf('ALL EXPERIMENTS COMPLETE!\n');
fprintf('Results saved to: comparison_results.csv\n');
fprintf('============================================================\n');

%% ========================== 7. SUMMARY STATISTICS ======================

fprintf('\nSUMMARY STATISTICS:\n');
fprintf('------------------------------------------------------------\n');

acc_columns = {'Phi_RFE_Acc', 'RFE_Acc', 'Lasso_Acc', 'mRMR_Acc', ...
               'ReliefF_Acc', 'GA_Acc', 'PSO_Acc', 'DT_Acc'};
time_columns = {'Phi_RFE_Time', 'RFE_Time', 'Lasso_Time', 'mRMR_Time', ...
                'ReliefF_Time', 'GA_Time', 'PSO_Time', 'DT_Time'};
num_cols = {'Phi_RFE_NumFeat', 'RFE_NumFeat', 'Lasso_NumFeat', 'mRMR_NumFeat', ...
            'ReliefF_NumFeat', 'GA_NumFeat', 'PSO_NumFeat', 'DT_NumFeat'};

fprintf('\nAverage Accuracy (%%):\n');
for j = 1:num_algorithms
    avg_acc = nanmean(Results.(acc_columns{j})) * 100;
    fprintf('  %-10s: %.2f%%\n', algorithms{j}, avg_acc);
end

fprintf('\nAverage Runtime (seconds):\n');
for j = 1:num_algorithms
    avg_time = nanmean(Results.(time_columns{j}));
    fprintf('  %-10s: %.2f sec\n', algorithms{j}, avg_time);
end

fprintf('\nAverage Number of Selected Features:\n');
for j = 1:num_algorithms
    avg_num = nanmean(Results.(num_cols{j}));
    fprintf('  %-10s: %.1f\n', algorithms{j}, avg_num);
end

%% ========================== 8. FRIEDMAN TEST ============================

fprintf('\n============================================================\n');
fprintf('STATISTICAL SIGNIFICANCE TEST (Friedman)\n');
fprintf('============================================================\n');

% --- Prepare data matrix ---
data_matrix = zeros(num_datasets, num_algorithms);
for j = 1:num_algorithms
    data_matrix(:, j) = Results.(acc_columns{j});
end

% --- Remove rows with NaN (incomplete datasets) ---
valid_rows = all(~isnan(data_matrix), 2);
data_matrix = data_matrix(valid_rows, :);

[num_rows, ~] = size(data_matrix);

if num_rows < 2
    fprintf('\n Skipping Friedman Test: Only %d dataset(s) available.\n', num_rows);
    fprintf('  Friedman test requires at least 2 datasets.\n');
    fprintf('  Run the full experiment on 10+ datasets to generate the CD diagram.\n');
else
    % --- Run Friedman test ---
    [p, ~, stats] = friedman(data_matrix, 1, 'off');
    
    fprintf('\n  Friedman Test Results:\n');
    fprintf('  ---------------------\n');
    fprintf('  p-value: %.6f\n', p);
    if p < 0.05
        fprintf(' Null hypothesis REJECTED (significant differences found)\n');
    else
        fprintf(' Null hypothesis NOT REJECTED (no significant differences)\n');
    end

    % --- EXTRACT RANKS (Handles all MATLAB versions) ---
    % Your MATLAB version returns 'meanranks' (not 'rank' or 'meanrank')
    if isfield(stats, 'meanranks')
        % Newer MATLAB versions (R2020b+)
        avg_ranks = stats.meanranks;
        fprintf(' Using stats.meanranks (field found)\n');
    elseif isfield(stats, 'meanrank')
        % Some MATLAB versions
        avg_ranks = stats.meanrank;
        fprintf(' Using stats.meanrank (field found)\n');
    elseif isfield(stats, 'rank')
        % Older MATLAB versions
        avg_ranks = mean(stats.rank, 1);
        fprintf(' Using stats.rank (field found)\n');
    elseif isfield(stats, 'ranks')
        avg_ranks = mean(stats.ranks, 1);
        fprintf(' Using stats.ranks (field found)\n');
    else
        % Fallback: compute ranks manually
        fprintf(' No rank field found. Computing ranks manually.\n');
        ranks = zeros(size(data_matrix));
        for i = 1:size(data_matrix, 1)
            [~, idx] = sort(data_matrix(i, :), 'descend');
            ranks(i, idx) = 1:num_algorithms;
        end
        avg_ranks = mean(ranks, 1);
        % Add ranks to stats for CD diagram
        stats.rank = ranks;
        stats.meanranks = avg_ranks;
        stats.n = size(data_matrix, 1);
        stats.colnames = algorithms;
        fprintf(' Manual ranks computed and added to stats.\n');
    end
    
    % --- Print average ranks ---
    fprintf('\n  Average Ranks (lower is better):\n');
    for j = 1:num_algorithms
        fprintf('    %-10s: %.2f\n', algorithms{j}, avg_ranks(j));
    end

    % --- Save rank information ---
    rank_info.algorithms = algorithms;
    rank_info.avg_ranks = avg_ranks;
    rank_info.p_value = p;
    rank_info.stats = stats;
    rank_info.data_matrix = data_matrix;
    save('friedman_results.mat', 'rank_info');

    % --- Generate CD Diagram ---
    fprintf('\n  Generating Critical Difference (CD) Diagram...\n');
    cd_diagram(stats, 'cd_diagram');
end

fprintf('\n All analyses complete!\n');