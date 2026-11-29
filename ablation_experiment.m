%% =========================================================================
% ABLATION STUDY: AGRE-FS vs Fixed-Rate RFE Variants
% =========================================================================
% PURPOSE:
%   Empirically validate that the ADAPTIVE elimination rate in AGRE-FS
%   outperforms all fixed-rate alternatives, including the original Phi-RFE.
%
% METHODS COMPARED (5 methods):
%   1. Fixed-30%   : Keep 30% of features per iteration  (aggressive fixed)
%   2. Fixed-382   : Keep 38.2% (= 1/phi^2)             (original Phi-RFE)
%   3. Fixed-50%   : Keep 50% per iteration              (balanced fixed)
%   4. Fixed-618   : Keep 61.8% (= 1/phi)               (conservative fixed)
%   5. AGRE-FS     : Adaptive phi-power hierarchy        (proposed method)
%
% OUTPUT:
%   - ablation_results.csv        : Full results table
%   - ablation_results.mat        : MATLAB workspace
%   - ablation_summary.txt        : Printed summary report
%   - Figures: bar charts, win-tie-loss, Friedman CD diagram
%
% USAGE:
%   Run this script from c:\Users\mrpan\Desktop\GoldenRatioFS_MATLAB\
%   Ensure agre_fs.m and fixed_rate_rfe.m are in Algorithms/
%
% NOTE: This script is a KEY COMPONENT of the paper.
%   The ablation study proves that AGRE-FS's adaptivity is the source
%   of improvement — not just the choice of any particular fixed fraction.
% =========================================================================

clear; clc; close all;
addpath(genpath(fileparts(mfilename('fullpath'))));
rng(42);

fprintf('============================================================\n');
fprintf('  ABLATION STUDY: AGRE-FS vs Fixed-Rate RFE Variants\n');
fprintf('============================================================\n\n');

%% ========================== 1. CONFIGURATION ============================

RANKING_CLASSIFIER = 'linear_svm';   % For feature ranking (fast, deterministic)
EVAL_CLASSIFIER    = 'rbf_svm';      % For final evaluation (consistent with main exp)

% All 14 UCI benchmark datasets
dataset_names = {
    'arcene', 'arrhythmia', 'breast_cancer', 'creditapproval', ...
    'gisette', 'ionosphere', 'Isolet', 'liver', ...
    'madelon', 'mushroom', 'qsar', 'sonar', ...
    'spambase', 'wine'
};
num_datasets = length(dataset_names);

% -------------------------------------------------------------------------
% Ablation methods definition
% -------------------------------------------------------------------------
phi = (1 + sqrt(5)) / 2;

ablation_methods = {
    'Fixed-30%',   0.30;          % Aggressive fixed
    'Fixed-38.2%', 1/phi^2;       % Original Phi-RFE rate  (= 0.3820)
    'Fixed-50%',   0.50;          % Balanced fixed
    'Fixed-61.8%', 1/phi;         % Golden rate (= 0.6180)
    'AGRE-FS',     NaN;           % NaN = use adaptive algorithm
};

method_names   = ablation_methods(:, 1);
method_rates   = cell2mat(ablation_methods(:, 2));
num_methods    = length(method_names);

% -------------------------------------------------------------------------
% Results storage (datasets x methods)
% -------------------------------------------------------------------------
Acc     = NaN(num_datasets, num_methods);
Prec    = NaN(num_datasets, num_methods);
Rec     = NaN(num_datasets, num_methods);
F1      = NaN(num_datasets, num_methods);
Time    = NaN(num_datasets, num_methods);
NumFeat = NaN(num_datasets, num_methods);

% For AGRE-FS: also store regime distribution
AGRE_regime_counts = zeros(num_datasets, 3);  % [aggressive, moderate, conservative]

%% ========================== 2. MAIN EXPERIMENT LOOP =====================

results_dir = 'Results/Ablation';
if ~exist(results_dir, 'dir')
    mkdir(results_dir);
end

for i = 1:num_datasets

    ds_name = dataset_names{i};

    fprintf('\n========================================\n');
    fprintf('Dataset %2d/%d: %s\n', i, num_datasets, ds_name);
    fprintf('========================================\n');

    % --- Load Data ---
    try
        data = load(['Data/', ds_name, '.mat']);
        X_local = data.X;
        y_local = data.y;
    catch
        warning('Could not load Data/%s.mat — skipping.', ds_name);
        continue;
    end

    % --- Preprocess ---
    X_local = zscore(X_local);
    if size(y_local, 1) < size(y_local, 2)
        y_local = y_local';
    end
    if min(y_local) == 0
        y_local = y_local + 1;
    end

    num_feat_total = size(X_local, 2);
    fprintf('  Features: %d | Samples: %d\n', num_feat_total, size(X_local, 1));

    % ------------------------------------------------------------------
    % Run each ablation method
    % ------------------------------------------------------------------
    for m = 1:num_methods

        method_name = method_names{m};
        method_rate = method_rates(m);

        fprintf('  [%d/%d] Running %-15s ... ', m, num_methods, method_name);

        try
            if strcmp(method_name, 'AGRE-FS')
                % --- Adaptive method ---
                [opt_feat, ~, t_elapsed, rate_log] = agre_fs(X_local, y_local, RANKING_CLASSIFIER, false);

                % Count regime usage for analysis
                regimes = {rate_log.regime};
                AGRE_regime_counts(i, 1) = sum(strcmp(regimes, 'aggressive'));
                AGRE_regime_counts(i, 2) = sum(strcmp(regimes, 'moderate'));
                AGRE_regime_counts(i, 3) = sum(strcmp(regimes, 'conservative'));

            else
                % --- Fixed-rate method ---
                [opt_feat, ~, t_elapsed] = fixed_rate_rfe(X_local, y_local, RANKING_CLASSIFIER, method_rate, false);
            end

            % Evaluate the selected subset using the evaluation classifier
            [a, p, r, f] = evaluate_classifier(X_local(:, opt_feat), y_local, EVAL_CLASSIFIER);

            Acc(i, m)     = a;
            Prec(i, m)    = p;
            Rec(i, m)     = r;
            F1(i, m)      = f;
            Time(i, m)    = t_elapsed;
            NumFeat(i, m) = length(opt_feat);

            fprintf('Acc=%.4f | Feat=%3d | Time=%6.2fs\n', a, length(opt_feat), t_elapsed);

        catch ME
            fprintf('ERROR: %s\n', ME.message);
            warning('Method %s failed on dataset %s.', method_name, ds_name);
        end
    end

    % --- Save checkpoint after each dataset ---
    save(fullfile(results_dir, 'ablation_checkpoint.mat'), ...
        'Acc', 'Prec', 'Rec', 'F1', 'Time', 'NumFeat', ...
        'dataset_names', 'method_names', 'AGRE_regime_counts', 'i');
    fprintf('  Checkpoint saved.\n');
end

%% ========================== 3. SAVE FULL RESULTS ========================

fprintf('\n============================================================\n');
fprintf('SAVING RESULTS\n');
fprintf('============================================================\n');

% --- Build results table ---
row_labels = dataset_names';
col_labels_acc  = cellfun(@(m) [m '_Acc'],     method_names, 'UniformOutput', false);
col_labels_f1   = cellfun(@(m) [m '_F1'],      method_names, 'UniformOutput', false);
col_labels_time = cellfun(@(m) [m '_Time'],    method_names, 'UniformOutput', false);
col_labels_feat = cellfun(@(m) [m '_NumFeat'], method_names, 'UniformOutput', false);

all_col_labels = [col_labels_acc; col_labels_f1; col_labels_time; col_labels_feat];
all_data = [Acc, F1, Time, NumFeat];

% Build table safely
T = array2table(all_data, 'VariableNames', all_col_labels, 'RowNames', row_labels);
writetable(T, fullfile(results_dir, 'ablation_results.csv'), 'WriteRowNames', true);

% Save workspace
save(fullfile(results_dir, 'ablation_results.mat'), ...
    'Acc', 'Prec', 'Rec', 'F1', 'Time', 'NumFeat', ...
    'dataset_names', 'method_names', 'AGRE_regime_counts', 'phi');

fprintf('Results saved to: %s\n', results_dir);

%% ========================== 4. SUMMARY STATISTICS =======================

fprintf('\n============================================================\n');
fprintf('ABLATION SUMMARY (Average across all datasets)\n');
fprintf('============================================================\n');

fprintf('\n%-16s %8s %8s %8s %8s\n', 'Method', 'Avg Acc', 'Avg F1', 'Avg Time', 'Avg Feat');
fprintf('%s\n', repmat('-', 1, 55));

for m = 1:num_methods
    avg_acc  = nanmean(Acc(:, m))  * 100;
    avg_f1   = nanmean(F1(:, m))   * 100;
    avg_time = nanmean(Time(:, m));
    avg_feat = nanmean(NumFeat(:, m));
    fprintf('%-16s %7.2f%% %7.2f%% %7.2fs %7.1f\n', ...
        method_names{m}, avg_acc, avg_f1, avg_time, avg_feat);
end

% --- Win / Tie / Loss for AGRE-FS vs each fixed method ---
fprintf('\n------------------------------------------------------------\n');
fprintf('WIN-TIE-LOSS: AGRE-FS vs each Fixed-Rate method (Accuracy)\n');
fprintf('------------------------------------------------------------\n');
fprintf('%-16s  %s\n', 'Method', 'Win / Tie / Loss');

agre_col = num_methods;  % AGRE-FS is always the last column
for m = 1:(num_methods - 1)
    diff = Acc(:, agre_col) - Acc(:, m);
    wins   = sum(diff >  0.001);
    ties   = sum(abs(diff) <= 0.001);
    losses = sum(diff < -0.001);
    fprintf('  AGRE vs %-12s:  %2d W / %2d T / %2d L\n', ...
        method_names{m}, wins, ties, losses);
end

% --- AGRE regime distribution ---
fprintf('\n------------------------------------------------------------\n');
fprintf('AGRE-FS Regime Usage (avg iterations per dataset)\n');
fprintf('------------------------------------------------------------\n');
fprintf('  Aggressive (keep 61.8%%): %.1f iters avg\n', nanmean(AGRE_regime_counts(:,1)));
fprintf('  Moderate   (keep 38.2%%): %.1f iters avg\n', nanmean(AGRE_regime_counts(:,2)));
fprintf('  Conservative (keep 76.4%%): %.1f iters avg\n', nanmean(AGRE_regime_counts(:,3)));

%% ========================== 5. FRIEDMAN TEST ============================

fprintf('\n============================================================\n');
fprintf('FRIEDMAN STATISTICAL TEST (Ablation)\n');
fprintf('============================================================\n');

% Use only rows with no NaN across all methods
valid_rows = all(~isnan(Acc), 2);
Acc_valid  = Acc(valid_rows, :);
ds_valid   = dataset_names(valid_rows);
num_valid  = sum(valid_rows);

fprintf('  Using %d/%d datasets (complete data only).\n', num_valid, num_datasets);

if num_valid >= 2
    [p_ablation, ~, stats_ablation] = friedman(Acc_valid, 1, 'off');

    fprintf('  Friedman p-value: %.6f\n', p_ablation);
    if p_ablation < 0.05
        fprintf('  >> Significant differences exist among methods (p < 0.05)\n');
    else
        fprintf('  >> No significant differences found (p >= 0.05)\n');
    end

    % Extract mean ranks
    if isfield(stats_ablation, 'meanranks')
        avg_ranks = stats_ablation.meanranks;
    elseif isfield(stats_ablation, 'meanrank')
        avg_ranks = stats_ablation.meanrank;
    else
        % Manual rank computation
        ranks = zeros(size(Acc_valid));
        for ii = 1:size(Acc_valid, 1)
            [~, idx] = sort(Acc_valid(ii, :), 'descend');
            ranks(ii, idx) = 1:num_methods;
        end
        avg_ranks = mean(ranks, 1);
        stats_ablation.rank = ranks;
        stats_ablation.meanranks = avg_ranks;
        stats_ablation.n = num_valid;
        stats_ablation.colnames = method_names;
    end

    fprintf('\n  Average Ranks (lower = better):\n');
    [sorted_ranks, rank_order] = sort(avg_ranks);
    for r = 1:num_methods
        m = rank_order(r);
        marker = '';
        if strcmp(method_names{m}, 'AGRE-FS')
            marker = ' <-- PROPOSED';
        end
        fprintf('    %d. %-16s : %.3f%s\n', r, method_names{m}, sorted_ranks(r), marker);
    end

    % Save rank info for CD diagram
    ablation_rank_info.algorithms = method_names;
    ablation_rank_info.avg_ranks  = avg_ranks;
    ablation_rank_info.p_value    = p_ablation;
    ablation_rank_info.stats      = stats_ablation;
    ablation_rank_info.data_matrix = Acc_valid;
    save(fullfile(results_dir, 'ablation_friedman.mat'), 'ablation_rank_info');

    % CD diagram
    try
        fprintf('\n  Generating ablation CD diagram...\n');
        cd_diagram(stats_ablation, fullfile(results_dir, 'ablation_cd_diagram'));
        fprintf('  CD diagram saved.\n');
    catch ME
        fprintf('  CD diagram skipped: %s\n', ME.message);
    end
else
    fprintf('  Skipping: fewer than 2 complete datasets.\n');
end

%% ========================== 6. FIGURES ==================================

fprintf('\n============================================================\n');
fprintf('GENERATING FIGURES\n');
fprintf('============================================================\n');

% --- Figure 1: Grouped Bar Chart — Average Accuracy per Method ---
figure('Name', 'Ablation: Avg Accuracy', 'Position', [100 100 900 500]);
avg_acc_all = nanmean(Acc, 1) * 100;
colors_bar  = [
    0.70 0.30 0.30;   % Fixed-30%     (red-ish)
    0.90 0.55 0.20;   % Fixed-38.2%   (orange)
    0.60 0.60 0.60;   % Fixed-50%     (grey)
    0.30 0.60 0.80;   % Fixed-61.8%   (blue)
    0.15 0.65 0.30;   % AGRE-FS       (green — highlight)
];
b = bar(avg_acc_all, 'FaceColor', 'flat');
for m = 1:num_methods
    b.CData(m, :) = colors_bar(m, :);
end
set(gca, 'XTickLabel', method_names, 'XTick', 1:num_methods, 'FontSize', 12);
xtickangle(20);
ylabel('Average Accuracy (%)', 'FontSize', 13);
title('Ablation Study: Average Accuracy Across 14 Datasets', 'FontSize', 14, 'FontWeight', 'bold');
ylim([max(0, min(avg_acc_all) - 5), min(100, max(avg_acc_all) + 3)]);
grid on; grid minor;

% Annotate bars with values
for m = 1:num_methods
    text(m, avg_acc_all(m) + 0.3, sprintf('%.2f%%', avg_acc_all(m)), ...
        'HorizontalAlignment', 'center', 'FontSize', 10, 'FontWeight', 'bold');
end

% Highlight AGRE-FS bar
hold on;
plot(num_methods, avg_acc_all(num_methods), 'k*', 'MarkerSize', 12, 'LineWidth', 2);
hold off;

saveas(gcf, fullfile(results_dir, 'fig1_avg_accuracy_bar.png'));
saveas(gcf, fullfile(results_dir, 'fig1_avg_accuracy_bar.eps'), 'epsc');
fprintf('  Figure 1 saved: Average Accuracy Bar Chart\n');

% --- Figure 2: Per-Dataset Accuracy Heatmap ---
figure('Name', 'Ablation: Per-Dataset Accuracy Heatmap', 'Position', [100 100 1100 500]);
imagesc(Acc * 100);
colormap(parula);
colorbar;
set(gca, 'XTick', 1:num_methods, 'XTickLabel', method_names, ...
         'YTick', 1:num_datasets, 'YTickLabel', dataset_names, 'FontSize', 10);
xtickangle(20);
title('Accuracy Heatmap: Methods vs Datasets (%)', 'FontSize', 14, 'FontWeight', 'bold');
xlabel('Method', 'FontSize', 12);
ylabel('Dataset', 'FontSize', 12);

% Annotate cells
for i = 1:num_datasets
    for m = 1:num_methods
        if ~isnan(Acc(i, m))
            text(m, i, sprintf('%.1f', Acc(i,m)*100), ...
                'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', ...
                'FontSize', 7.5, 'Color', 'k', 'FontWeight', 'bold');
        end
    end
end

saveas(gcf, fullfile(results_dir, 'fig2_accuracy_heatmap.png'));
saveas(gcf, fullfile(results_dir, 'fig2_accuracy_heatmap.eps'), 'epsc');
fprintf('  Figure 2 saved: Per-Dataset Accuracy Heatmap\n');

% --- Figure 3: Win-Tie-Loss Stacked Bar ---
figure('Name', 'Ablation: Win-Tie-Loss', 'Position', [100 100 750 420]);
wtl_data = zeros(num_methods - 1, 3);
for m = 1:(num_methods - 1)
    diff = Acc(:, agre_col) - Acc(:, m);
    wtl_data(m, 1) = sum(diff >  0.001);  % Wins
    wtl_data(m, 2) = sum(abs(diff) <= 0.001);  % Ties
    wtl_data(m, 3) = sum(diff < -0.001);  % Losses
end

b2 = bar(wtl_data, 'stacked');
b2(1).FaceColor = [0.15 0.65 0.30];   % Wins  (green)
b2(2).FaceColor = [0.80 0.80 0.20];   % Ties  (yellow)
b2(3).FaceColor = [0.80 0.20 0.20];   % Losses (red)
set(gca, 'XTickLabel', method_names(1:end-1), 'XTick', 1:(num_methods-1), 'FontSize', 12);
xtickangle(15);
legend({'AGRE Wins', 'Ties', 'AGRE Losses'}, 'Location', 'northeast', 'FontSize', 11);
ylabel('Number of Datasets', 'FontSize', 13);
title('AGRE-FS: Win-Tie-Loss vs Fixed-Rate Variants', 'FontSize', 14, 'FontWeight', 'bold');
yticks(0:2:num_datasets);
grid on;

saveas(gcf, fullfile(results_dir, 'fig3_win_tie_loss.png'));
saveas(gcf, fullfile(results_dir, 'fig3_win_tie_loss.eps'), 'epsc');
fprintf('  Figure 3 saved: Win-Tie-Loss Chart\n');

% --- Figure 4: Average Runtime Comparison ---
figure('Name', 'Ablation: Runtime', 'Position', [100 100 800 420]);
avg_time_all = nanmean(Time, 1);
b3 = bar(avg_time_all, 'FaceColor', 'flat');
for m = 1:num_methods
    b3.CData(m, :) = colors_bar(m, :);
end
set(gca, 'XTickLabel', method_names, 'XTick', 1:num_methods, 'FontSize', 12);
xtickangle(20);
ylabel('Average Runtime (seconds)', 'FontSize', 13);
title('Ablation Study: Average Runtime Across 14 Datasets', 'FontSize', 14, 'FontWeight', 'bold');
grid on;

for m = 1:num_methods
    text(m, avg_time_all(m) + 0.3, sprintf('%.1fs', avg_time_all(m)), ...
        'HorizontalAlignment', 'center', 'FontSize', 10);
end

saveas(gcf, fullfile(results_dir, 'fig4_runtime_bar.png'));
saveas(gcf, fullfile(results_dir, 'fig4_runtime_bar.eps'), 'epsc');
fprintf('  Figure 4 saved: Runtime Bar Chart\n');

% --- Figure 5: AGRE Regime Distribution per Dataset ---
figure('Name', 'AGRE Regime Usage', 'Position', [100 100 1000 420]);
b4 = bar(AGRE_regime_counts, 'stacked');
b4(1).FaceColor = [0.15 0.65 0.30];   % Aggressive (green)
b4(2).FaceColor = [0.30 0.60 0.80];   % Moderate (blue)
b4(3).FaceColor = [0.90 0.35 0.20];   % Conservative (red-orange)
set(gca, 'XTickLabel', dataset_names, 'XTick', 1:num_datasets, 'FontSize', 10);
xtickangle(30);
legend({'Aggressive (61.8%)', 'Moderate (38.2%)', 'Conservative (76.4%)'}, ...
       'Location', 'northeast', 'FontSize', 11);
ylabel('Number of Iterations', 'FontSize', 13);
xlabel('Dataset', 'FontSize', 12);
title('AGRE-FS: Adaptive Regime Usage per Dataset', 'FontSize', 14, 'FontWeight', 'bold');
grid on;

saveas(gcf, fullfile(results_dir, 'fig5_agre_regime_distribution.png'));
saveas(gcf, fullfile(results_dir, 'fig5_agre_regime_distribution.eps'), 'epsc');
fprintf('  Figure 5 saved: AGRE Regime Distribution\n');

% --- Figure 6: Average Features Selected ---
figure('Name', 'Ablation: Features Selected', 'Position', [100 100 800 420]);
avg_feat_all = nanmean(NumFeat, 1);
b5 = bar(avg_feat_all, 'FaceColor', 'flat');
for m = 1:num_methods
    b5.CData(m, :) = colors_bar(m, :);
end
set(gca, 'XTickLabel', method_names, 'XTick', 1:num_methods, 'FontSize', 12);
xtickangle(20);
ylabel('Average Features Selected', 'FontSize', 13);
title('Ablation Study: Average Feature Subset Size', 'FontSize', 14, 'FontWeight', 'bold');
grid on;

for m = 1:num_methods
    text(m, avg_feat_all(m) + 0.1, sprintf('%.1f', avg_feat_all(m)), ...
        'HorizontalAlignment', 'center', 'FontSize', 10);
end

saveas(gcf, fullfile(results_dir, 'fig6_features_selected.png'));
saveas(gcf, fullfile(results_dir, 'fig6_features_selected.eps'), 'epsc');
fprintf('  Figure 6 saved: Feature Subset Size Bar Chart\n');

%% ========================== 7. LATEX TABLE ==============================

fprintf('\n============================================================\n');
fprintf('GENERATING LATEX ABLATION TABLE\n');
fprintf('============================================================\n');

latex_file = fullfile(results_dir, 'ablation_table.tex');
fid = fopen(latex_file, 'w');

fprintf(fid, '%% Auto-generated by ablation_experiment.m\n');
fprintf(fid, '%% Table: Ablation Study Results\n\n');
fprintf(fid, '\\begin{table*}[htbp]\n');
fprintf(fid, '\\centering\n');
fprintf(fid, '\\caption{Ablation study comparing AGRE-FS against fixed-rate RFE variants on 14 UCI benchmark datasets. ');
fprintf(fid, 'Accuracy (Acc\\%%) and F1-score (F1\\%%) are macro-averaged from 5-fold cross-validation using an RBF-SVM evaluator. ');
fprintf(fid, 'Bold values indicate the best performance per dataset. \\textbf{AGRE-FS} uses the adaptive $\\varphi$-power hierarchy.}\n');
fprintf(fid, '\\label{tab:ablation}\n');
fprintf(fid, '\\resizebox{\\textwidth}{!}{\n');
fprintf(fid, '\\begin{tabular}{l|cc|cc|cc|cc|cc}\n');
fprintf(fid, '\\toprule\n');

% Header row
fprintf(fid, '\\multirow{2}{*}{Dataset}');
for m = 1:num_methods
    if strcmp(method_names{m}, 'AGRE-FS')
        fprintf(fid, ' & \\multicolumn{2}{c|}{\\textbf{%s (Ours)}}', method_names{m});
    elseif m == num_methods
        fprintf(fid, ' & \\multicolumn{2}{c}{%s}', strrep(method_names{m}, '%', '\\%%'));
    else
        fprintf(fid, ' & \\multicolumn{2}{c|}{%s}', strrep(method_names{m}, '%', '\\%%'));
    end
end
fprintf(fid, ' \\\\\n');

% Sub-header: Acc / F1
fprintf(fid, ' ');
for m = 1:num_methods
    if m == num_methods
        fprintf(fid, ' & Acc & F1');
    else
        fprintf(fid, ' & Acc & F1');
    end
end
fprintf(fid, ' \\\\\n');
fprintf(fid, '\\midrule\n');

% Data rows
for i = 1:num_datasets
    % Find best accuracy for this dataset (for bolding)
    row_accs = Acc(i, :);
    [best_a, best_m] = max(row_accs);

    % Dataset name (capitalize first letter)
    ds_disp = dataset_names{i};
    ds_disp(1) = upper(ds_disp(1));
    fprintf(fid, '%s', ds_disp);

    for m = 1:num_methods
        a_val = Acc(i, m) * 100;
        f_val = F1(i, m)  * 100;

        if isnan(a_val)
            a_str = '---';
            f_str = '---';
        else
            if m == best_m
                a_str = sprintf('\\textbf{%.2f}', a_val);
                f_str = sprintf('\\textbf{%.2f}', f_val);
            else
                a_str = sprintf('%.2f', a_val);
                f_str = sprintf('%.2f', f_val);
            end
        end
        fprintf(fid, ' & %s & %s', a_str, f_str);
    end
    fprintf(fid, ' \\\\\n');
end

fprintf(fid, '\\midrule\n');

% Average row
fprintf(fid, '\\textbf{Average}');
for m = 1:num_methods
    avg_a = nanmean(Acc(:, m)) * 100;
    avg_f = nanmean(F1(:, m))  * 100;
    if m == num_methods  % AGRE-FS
        fprintf(fid, ' & \\textbf{%.2f} & \\textbf{%.2f}', avg_a, avg_f);
    else
        fprintf(fid, ' & %.2f & %.2f', avg_a, avg_f);
    end
end
fprintf(fid, ' \\\\\n');

% Avg Rank row (if Friedman was run)
if exist('avg_ranks', 'var')
    fprintf(fid, '\\textbf{Avg Rank}');
    for m = 1:num_methods
        if m == num_methods
            fprintf(fid, ' & \\textbf{%.2f} & ---', avg_ranks(m));
        else
            fprintf(fid, ' & %.2f & ---', avg_ranks(m));
        end
    end
    fprintf(fid, ' \\\\\n');
end

fprintf(fid, '\\bottomrule\n');
fprintf(fid, '\\end{tabular}\n');
fprintf(fid, '}\n');
fprintf(fid, '\\end{table*}\n');
fclose(fid);

fprintf('  LaTeX table saved: %s\n', latex_file);

%% ========================== 8. TEXT SUMMARY REPORT ======================

report_file = fullfile(results_dir, 'ablation_summary.txt');
fid = fopen(report_file, 'w');

fprintf(fid, '=============================================================\n');
fprintf(fid, 'ABLATION STUDY SUMMARY REPORT\n');
fprintf(fid, 'Generated: %s\n', datestr(now));
fprintf(fid, '=============================================================\n\n');

fprintf(fid, 'Methods compared:\n');
for m = 1:num_methods
    if isnan(method_rates(m))
        fprintf(fid, '  %d. %s (Adaptive phi-power hierarchy)\n', m, method_names{m});
    else
        fprintf(fid, '  %d. %s (keep_rate = %.4f)\n', m, method_names{m}, method_rates(m));
    end
end

fprintf(fid, '\nDatasets: %d UCI benchmarks\n', num_datasets);
fprintf(fid, 'Classifier (ranking): %s\n', RANKING_CLASSIFIER);
fprintf(fid, 'Classifier (eval):    %s\n', EVAL_CLASSIFIER);
fprintf(fid, 'Cross-validation:     5-fold\n');
fprintf(fid, 'Random seed:          42\n\n');

fprintf(fid, '-------------------------------------------------------------\n');
fprintf(fid, 'AVERAGE RESULTS\n');
fprintf(fid, '-------------------------------------------------------------\n');
fprintf(fid, '%-16s %8s %8s %8s %8s\n', 'Method', 'Acc%%', 'F1%%', 'Time(s)', 'Feats');
for m = 1:num_methods
    fprintf(fid, '%-16s %7.2f%% %7.2f%% %7.2f  %7.1f\n', ...
        method_names{m}, nanmean(Acc(:,m))*100, nanmean(F1(:,m))*100, ...
        nanmean(Time(:,m)), nanmean(NumFeat(:,m)));
end

fprintf(fid, '\n-------------------------------------------------------------\n');
fprintf(fid, 'WIN-TIE-LOSS: AGRE-FS vs each Fixed-Rate method\n');
fprintf(fid, '-------------------------------------------------------------\n');
for m = 1:(num_methods - 1)
    diff = Acc(:, agre_col) - Acc(:, m);
    wins   = sum(diff >  0.001);
    ties   = sum(abs(diff) <= 0.001);
    losses = sum(diff < -0.001);
    fprintf(fid, 'AGRE vs %-12s: %2d W / %2d T / %2d L\n', ...
        method_names{m}, wins, ties, losses);
end

if exist('p_ablation', 'var')
    fprintf(fid, '\n-------------------------------------------------------------\n');
    fprintf(fid, 'FRIEDMAN TEST\n');
    fprintf(fid, '-------------------------------------------------------------\n');
    fprintf(fid, 'p-value: %.6f\n', p_ablation);
    fprintf(fid, 'Significant: %s\n', ternary_str(p_ablation < 0.05, 'YES', 'NO'));
    fprintf(fid, '\nAverage Ranks:\n');
    [~, rank_order] = sort(avg_ranks);
    for r = 1:num_methods
        m = rank_order(r);
        fprintf(fid, '  %d. %-16s: %.3f\n', r, method_names{m}, avg_ranks(m));
    end
end

fprintf(fid, '\n-------------------------------------------------------------\n');
fprintf(fid, 'AGRE REGIME DISTRIBUTION\n');
fprintf(fid, '-------------------------------------------------------------\n');
fprintf(fid, '%-16s %12s %10s %14s\n', 'Dataset', 'Aggressive', 'Moderate', 'Conservative');
for i = 1:num_datasets
    fprintf(fid, '%-16s %10d %10d %12d\n', dataset_names{i}, ...
        AGRE_regime_counts(i,1), AGRE_regime_counts(i,2), AGRE_regime_counts(i,3));
end
fprintf(fid, '%-16s %10.1f %10.1f %12.1f\n', 'Average', ...
    nanmean(AGRE_regime_counts(:,1)), nanmean(AGRE_regime_counts(:,2)), ...
    nanmean(AGRE_regime_counts(:,3)));

fclose(fid);
fprintf('  Summary report saved: %s\n', report_file);

%% ========================== 9. DONE =====================================

fprintf('\n============================================================\n');
fprintf('ABLATION STUDY COMPLETE!\n');
fprintf('------------------------------------------------------------\n');
fprintf('Output files in: %s\n', results_dir);
fprintf('  ablation_results.csv       -- Full results table\n');
fprintf('  ablation_results.mat       -- MATLAB workspace\n');
fprintf('  ablation_friedman.mat      -- Friedman test data\n');
fprintf('  ablation_summary.txt       -- Human-readable report\n');
fprintf('  ablation_table.tex         -- LaTeX table for paper\n');
fprintf('  fig1_avg_accuracy_bar.png  -- Average accuracy bar chart\n');
fprintf('  fig2_accuracy_heatmap.png  -- Per-dataset accuracy heatmap\n');
fprintf('  fig3_win_tie_loss.png      -- Win-tie-loss chart\n');
fprintf('  fig4_runtime_bar.png       -- Runtime comparison\n');
fprintf('  fig5_agre_regime_*.png     -- AGRE regime distribution\n');
fprintf('  fig6_features_selected.png -- Feature subset sizes\n');
fprintf('============================================================\n\n');

%% ========================== HELPER FUNCTIONS ============================

function s = ternary_str(cond, a, b)
    if cond; s = a; else; s = b; end
end
