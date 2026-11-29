%% GENERATE PUBLICATION FIGURES FOR AGRE-FS PAPER
% Generates:
% 1. main_cd_diagram: Proper Demsar Critical Difference Diagram (Rank 1 = Best)
% 2. fig_runtime_scaling: Runtime comparison on log-scale across dimensionalities
% 3. fig_pareto_tradeoff: Accuracy vs. Feature Subset Size Pareto comparison

clear; clc; close all;

output_dir = 'c:/Users/mrpan/Desktop/GoldenRatioFS_MATLAB/Paper_LaTeX/figures';
if ~exist(output_dir, 'dir')
    mkdir(output_dir);
end

%% ==================== 1. CRITICAL DIFFERENCE DIAGRAM ====================
fprintf('Generating Demsar Critical Difference Diagram...\n');

% Ranks from Table 5 (11 common datasets, Rank 1 = Best)
alg_names = {'RFE', 'Lasso', 'AGRE-FS', 'GA', 'PSO', 'mRMR', 'ReliefF', 'DT'};
ranks = [2.27, 2.95, 3.41, 3.77, 4.41, 5.86, 6.05, 7.27];
CD = 3.17;
num_algs = length(ranks);

fig1 = figure('Position', [100, 100, 850, 320], 'Color', 'w');
hold on;

% Axis limits
x_min = 1;
x_max = 8;
xlim([x_min - 0.5, x_max + 0.5]);
ylim([-0.5, 3.5]);

% Main axis line
plot([x_min, x_max], [0, 0], 'k-', 'LineWidth', 2);

% Ticks and tick labels
for r = 1:8
    plot([r, r], [-0.1, 0.1], 'k-', 'LineWidth', 1.5);
    text(r, -0.35, sprintf('%d', r), 'HorizontalAlignment', 'center', ...
        'FontSize', 11, 'FontWeight', 'bold');
end
text(4.5, -0.75, 'Average Rank (Rank 1 = Best Accuracy)', ...
    'HorizontalAlignment', 'center', 'FontSize', 12, 'FontWeight', 'bold');

% Draw Critical Difference bar at the top
cd_x_start = 2.0;
cd_x_end = cd_x_start + CD;
plot([cd_x_start, cd_x_end], [2.8, 2.8], 'k-', 'LineWidth', 2.5);
plot([cd_x_start, cd_x_start], [2.65, 2.95], 'k-', 'LineWidth', 2.5);
plot([cd_x_end, cd_x_end], [2.65, 2.95], 'k-', 'LineWidth', 2.5);
text((cd_x_start + cd_x_end)/2, 3.05, sprintf('CD = %.2f (\\alpha = 0.05)', CD), ...
    'HorizontalAlignment', 'center', 'FontSize', 11, 'FontWeight', 'bold');

% Plot algorithm points and labels
colors = [
    0.2 0.2 0.2;     % RFE (dark grey)
    0.3 0.5 0.7;     % Lasso (blue-grey)
    0.0 0.6 0.2;     % AGRE-FS (vibrant green, proposed)
    0.8 0.5 0.1;     % GA (orange)
    0.6 0.3 0.7;     % PSO (purple)
    0.5 0.5 0.5;     % mRMR (grey)
    0.4 0.6 0.4;     % ReliefF (light green-grey)
    0.8 0.2 0.2      % DT (red)
];

% Alternating label heights for clarity
y_offsets = [0.8, 1.4, 2.0, 0.8, 1.4, 0.8, 1.4, 0.8];

for i = 1:num_algs
    r = ranks(i);
    y_pt = y_offsets(i);
    
    % Stem line to axis
    if strcmp(alg_names{i}, 'AGRE-FS')
        plot([r, r], [0, y_pt], 'Color', [0.0 0.6 0.2], 'LineStyle', '--', 'LineWidth', 1.8);
        plot(r, 0, 's', 'MarkerSize', 10, 'MarkerFaceColor', [0.0 0.6 0.2], 'MarkerEdgeColor', 'k');
        plot(r, y_pt, 's', 'MarkerSize', 12, 'MarkerFaceColor', [0.0 0.6 0.2], 'MarkerEdgeColor', 'k');
        text(r, y_pt + 0.22, sprintf('\\textbf{%s (%.2f)}', alg_names{i}, r), ...
            'HorizontalAlignment', 'center', 'FontSize', 11, 'FontWeight', 'bold', ...
            'Color', [0.0 0.5 0.15], 'Interpreter', 'latex');
    else
        plot([r, r], [0, y_pt], 'Color', [0.4 0.4 0.4], 'LineStyle', ':', 'LineWidth', 1.2);
        plot(r, 0, 'o', 'MarkerSize', 8, 'MarkerFaceColor', colors(i,:), 'MarkerEdgeColor', 'k');
        plot(r, y_pt, 'o', 'MarkerSize', 9, 'MarkerFaceColor', colors(i,:), 'MarkerEdgeColor', 'k');
        text(r, y_pt + 0.22, sprintf('%s (%.2f)', alg_names{i}, r), ...
            'HorizontalAlignment', 'center', 'FontSize', 10, 'FontWeight', 'normal');
    end
end

% Draw Demsar equivalence bars (connecting cliques)
% Clique 1: RFE (2.27) to PSO (4.41) -> diff = 2.14 <= 3.17
line([2.27, 4.41], [-0.15, -0.15], 'Color', [0.2 0.2 0.8], 'LineWidth', 3.5);
% Clique 2: Lasso (2.95) to ReliefF (6.05) -> diff = 3.10 <= 3.17
line([2.95, 6.05], [-0.25, -0.25], 'Color', [0.2 0.6 0.3], 'LineWidth', 3.5);

axis off;
title('Demsar Critical Difference Diagram (Nemenyi Post-Hoc Test, \alpha = 0.05)', ...
    'FontSize', 13, 'FontWeight', 'bold');

saveas(fig1, fullfile(output_dir, 'main_cd_diagram.png'));
saveas(fig1, fullfile(output_dir, 'main_cd_diagram.eps'), 'epsc');
fprintf('  Saved main_cd_diagram.png and .eps\n');

%% ==================== 2. RUNTIME SCALING CHART ====================
fprintf('Generating Runtime Scaling Chart...\n');

% Selected representative datasets spanning low to very high dimensionality
% Dataset, d, AGRE, RFE, Lasso, GA, PSO
ds_names = {'Wine', 'Sonar', 'Arrhythmia', 'Madelon', 'Isolet', 'Gisette', 'Arcene'};
dim = [13, 60, 279, 500, 617, 5000, 10000];

% Times in seconds from comparison_results.csv
t_agre  = [1.18, 0.66, 52.74, 288.98, 74.61, 329.31, 2.62];
t_rfe   = [1.26, 5.41, 1925.27, 26633.49, 6023.23, NaN, NaN];
t_lasso = [0.16, 0.16, 42.73, 3.37, 53.14, 111.57, 2.00];
t_ga    = [44.86, 22.82, 4395.03, 25982.46, 3051.70, NaN, NaN];
t_pso   = [64.17, 86.10, 2240.02, 56610.54, 12909.35, NaN, NaN];

fig2 = figure('Position', [100, 100, 750, 420], 'Color', 'w');
hold on;

x = 1:length(dim);

% Plot curves on log-scale
semilogy(x, t_agre, 's-', 'Color', [0.0 0.65 0.25], 'LineWidth', 2.5, 'MarkerSize', 8, ...
    'MarkerFaceColor', [0.0 0.65 0.25], 'DisplayName', 'AGRE-FS (Proposed)');
semilogy(x(1:5), t_rfe(1:5), 'o--', 'Color', [0.85 0.2 0.2], 'LineWidth', 2, 'MarkerSize', 7, ...
    'MarkerFaceColor', [0.85 0.2 0.2], 'DisplayName', 'RFE (Step-by-step)');
semilogy(x, t_lasso, '^:', 'Color', [0.2 0.4 0.8], 'LineWidth', 1.8, 'MarkerSize', 7, ...
    'MarkerFaceColor', [0.2 0.4 0.8], 'DisplayName', 'Lasso');
semilogy(x(1:5), t_ga(1:5), 'd-.', 'Color', [0.9 0.55 0.1], 'LineWidth', 1.8, 'MarkerSize', 7, ...
    'MarkerFaceColor', [0.9 0.55 0.1], 'DisplayName', 'GA');
semilogy(x(1:5), t_pso(1:5), 'v-.', 'Color', [0.6 0.3 0.7], 'LineWidth', 1.8, 'MarkerSize', 7, ...
    'MarkerFaceColor', [0.6 0.3 0.7], 'DisplayName', 'PSO');

% Annotate timeout/memory limit for RFE/GA/PSO on Arcene & Gisette
text(6, 1500, 'RFE / GA / PSO\nOOM / Timeout\n(d \ge 5000)', ...
    'Color', [0.7 0.1 0.1], 'FontSize', 9, 'HorizontalAlignment', 'center', ...
    'FontWeight', 'bold', 'BackgroundColor', [1 0.95 0.95]);

set(gca, 'XTick', x, 'XTickLabel', strcat(ds_names, ' (d=', string(dim), ')'), ...
    'FontSize', 10);
xtickangle(25);
ylabel('Execution Time (seconds, log_{10} scale)', 'FontSize', 12, 'FontWeight', 'bold');
xlabel('Dataset (ordered by feature dimensionality d)', 'FontSize', 12, 'FontWeight', 'bold');
title('Computational Scalability Across Feature Dimensionality', 'FontSize', 13, 'FontWeight', 'bold');
grid on; grid minor;
legend('Location', 'northwest', 'FontSize', 10);
ylim([0.05, 100000]);

saveas(fig2, fullfile(output_dir, 'fig_runtime_scaling.png'));
saveas(fig2, fullfile(output_dir, 'fig_runtime_scaling.eps'), 'epsc');
fprintf('  Saved fig_runtime_scaling.png and .eps\n');

%% ==================== 3. FEATURE PARSIMONY & ACCURACY ====================
fprintf('Generating Feature Parsimony & Accuracy Pareto Plot...\n');

% 11 common datasets average
% Accuracy: RFE=90.34, Lasso=89.65, AGRE=89.68, GA=89.29, PSO=88.95, mRMR=87.06, ReliefF=87.38, DT=83.89
% Average features selected across 11 datasets
% Let's read from comparison_results.csv
Results = readtable('c:/Users/mrpan/Desktop/GoldenRatioFS_MATLAB/Results/GRFS_Full_Process/GRFS_Full_Process/comparison_results.csv');

% Filter 11 common datasets (exclude arcene, creditapproval, gisette)
valid_idx = ~isnan(Results.RFE_Acc);
sub = Results(valid_idx, :);

mean_acc = [
    mean(sub.Phi_RFE_Acc)*100, ...
    mean(sub.RFE_Acc)*100, ...
    mean(sub.Lasso_Acc)*100, ...
    mean(sub.mRMR_Acc)*100, ...
    mean(sub.ReliefF_Acc)*100, ...
    mean(sub.GA_Acc)*100, ...
    mean(sub.PSO_Acc)*100, ...
    mean(sub.DT_Acc)*100
];

mean_feat = [
    mean(sub.Phi_RFE_NumFeat), ...
    mean(sub.RFE_NumFeat), ...
    mean(sub.Lasso_NumFeat), ...
    mean(sub.mRMR_NumFeat), ...
    mean(sub.ReliefF_NumFeat), ...
    mean(sub.GA_NumFeat), ...
    mean(sub.PSO_NumFeat), ...
    mean(sub.DT_NumFeat)
];

names = {'AGRE-FS', 'RFE', 'Lasso', 'mRMR', 'ReliefF', 'GA', 'PSO', 'Decision Tree'};

fig3 = figure('Position', [100, 100, 750, 450], 'Color', 'w');
hold on;

% Plot each algorithm in Feature vs Accuracy space
for i = 1:length(names)
    if strcmp(names{i}, 'AGRE-FS')
        scatter(mean_feat(i), mean_acc(i), 180, 's', 'filled', ...
            'MarkerFaceColor', [0.0 0.65 0.25], 'MarkerEdgeColor', 'k', 'LineWidth', 1.5);
        text(mean_feat(i) + 2, mean_acc(i) + 0.35, ...
            sprintf('\\textbf{%s (Ours)}\n[%.1f feats, %.2f\\%%]', names{i}, mean_feat(i), mean_acc(i)), ...
            'FontSize', 10, 'FontWeight', 'bold', 'Color', [0.0 0.5 0.15], 'Interpreter', 'latex');
    else
        scatter(mean_feat(i), mean_acc(i), 120, 'o', 'filled', ...
            'MarkerFaceColor', colors(i,:), 'MarkerEdgeColor', 'k');
        text(mean_feat(i) + 2, mean_acc(i) - 0.25, ...
            sprintf('%s\n(%.1f, %.2f%%)', names{i}, mean_feat(i), mean_acc(i)), ...
            'FontSize', 9);
    end
end

% Visual quadrants / guides
xlabel('Average Feature Subset Size (Lower is More Parsimonious)', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('Mean Classification Accuracy (%)', 'FontSize', 12, 'FontWeight', 'bold');
title('Accuracy vs. Feature Subset Size Trade-Off (11 Benchmark Datasets)', ...
    'FontSize', 13, 'FontWeight', 'bold');
grid on; grid minor;
xlim([0, max(mean_feat) + 25]);
ylim([82, 92]);

% Annotate Pareto Ideal Zone
annotation('textbox', [0.15, 0.78, 0.26, 0.12], ...
    'String', {'\bf\color[rgb]{0,0.5,0.15}Optimal Trade-Off Zone', ...
               '(High Accuracy, Low Feature Count)'}, ...
    'EdgeColor', [0.0 0.65 0.25], 'LineWidth', 1.5, 'BackgroundColor', [0.93 0.98 0.93]);

saveas(fig3, fullfile(output_dir, 'fig_pareto_tradeoff.png'));
saveas(fig3, fullfile(output_dir, 'fig_pareto_tradeoff.eps'), 'epsc');
fprintf('  Saved fig_pareto_tradeoff.png and .eps\n');

fprintf('All publication figures successfully generated!\n');
