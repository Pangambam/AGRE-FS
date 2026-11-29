function cd_diagram(stats, filename)
% CD_DIAGRAM: Generate Critical Difference diagram for Friedman test
%
% Inputs:
%   stats    : Output from friedman() function
%   filename : (Optional) Name to save the figure

% --- Debug: Show available fields ---
fprintf('  CD Diagram: Available fields in stats: %s\n', strjoin(fieldnames(stats), ', '));

% --- Extract rank information ---
if isfield(stats, 'meanranks')
    avg_ranks = stats.meanranks;
    if isfield(stats, 'n')
        num_datasets = stats.n;
    else
        num_datasets = length(avg_ranks);
    end
elseif isfield(stats, 'meanrank')
    avg_ranks = stats.meanrank;
    if isfield(stats, 'n')
        num_datasets = stats.n;
    else
        num_datasets = length(avg_ranks);
    end
elseif isfield(stats, 'rank')
    avg_ranks = mean(stats.rank, 1);
    num_datasets = size(stats.rank, 1);
elseif isfield(stats, 'ranks')
    avg_ranks = mean(stats.ranks, 1);
    num_datasets = size(stats.ranks, 1);
else
    error('Could not find rank information in stats structure.');
end

num_algorithms = length(avg_ranks);

% --- Get algorithm names ---
% Handle the case where algorithms are in source or colnames
algorithms = {};
if isfield(stats, 'colnames')
    algorithms = stats.colnames;
elseif isfield(stats, 'source')
    % source can be a single string, a cell array, or a character array
    if ischar(stats.source)
        algorithms = cellstr(stats.source);
    elseif iscell(stats.source)
        algorithms = stats.source;
    end
end

% --- If algorithms is empty or wrong length, create generic names ---
if isempty(algorithms) || length(algorithms) ~= num_algorithms
    fprintf('  CD Diagram: Creating generic algorithm names (length %d)\n', num_algorithms);
    algorithms = cell(num_algorithms, 1);
    for i = 1:num_algorithms
        algorithms{i} = sprintf('Alg%d', i);
    end
end

% Ensure algorithms is a column cell array
if size(algorithms, 1) == 1
    algorithms = algorithms';
end

% --- Check if we have enough datasets ---
if num_datasets < 3
    fprintf('  WARNING: Only %d datasets available. CD diagram requires at least 3 datasets.\n', num_datasets);
    fprintf('  The diagram will be produced but may not be statistically meaningful.\n');
end

% --- Compute Critical Difference ---
q_alpha = 2.950;
CD = q_alpha * sqrt(num_algorithms * (num_algorithms + 1) / (6 * num_datasets));

fprintf('  CD Diagram: CD = %.4f (num_datasets=%d, num_algorithms=%d)\n', CD, num_datasets, num_algorithms);

% --- Sort algorithms by rank ---
[~, sort_idx] = sort(avg_ranks, 'ascend');

% --- Create figure ---
figure('Position', [100, 100, 800, 400]);
hold on;

x_min = min(avg_ranks) - CD - 0.5;
x_max = max(avg_ranks) + CD + 0.5;
xlim([x_min, x_max]);
ylim([0, num_algorithms + 1]);

% Draw axis line
plot([x_min, x_max], [0, 0], 'k-', 'LineWidth', 2);

% Draw CD line
plot([0, 0], [-0.5, 0.5], 'k-', 'LineWidth', 2);
text(0, -0.8, 'CD', 'FontSize', 10, 'HorizontalAlignment', 'center');

% Plot each algorithm
colors = lines(num_algorithms);
for i = 1:num_algorithms
    alg_idx = sort_idx(i);
    rank = avg_ranks(alg_idx);
    y_pos = num_algorithms - i + 1;
    
    plot(rank, y_pos, 'o', 'MarkerSize', 12, 'MarkerFaceColor', colors(i,:), ...
         'MarkerEdgeColor', 'k', 'LineWidth', 1.5);
    
    alg_name = algorithms{alg_idx};
    if length(alg_name) > 15
        alg_name = alg_name(1:15);
    end
    text(rank + 0.1, y_pos, alg_name, 'FontSize', 11, 'VerticalAlignment', 'middle');
end

% Draw connecting lines for algorithms that are NOT significantly different
for i = 1:num_algorithms
    for j = i+1:num_algorithms
        alg1 = sort_idx(i);
        alg2 = sort_idx(j);
        if abs(avg_ranks(alg1) - avg_ranks(alg2)) < CD
            y_pos1 = num_algorithms - i + 1;
            y_pos2 = num_algorithms - j + 1;
            mid_y = (y_pos1 + y_pos2) / 2;
            
            min_rank = min(avg_ranks(alg1), avg_ranks(alg2));
            max_rank = max(avg_ranks(alg1), avg_ranks(alg2));
            
            plot([min_rank, max_rank], [mid_y, mid_y], 'k-', 'LineWidth', 2);
            plot([min_rank, min_rank], [mid_y - 0.1, mid_y + 0.1], 'k-', 'LineWidth', 2);
            plot([max_rank, max_rank], [mid_y - 0.1, mid_y + 0.1], 'k-', 'LineWidth', 2);
        end
    end
end

xlabel('Average Rank (Lower is Better)', 'FontSize', 12);
title('Critical Difference (CD) Diagram - Friedman Test', 'FontSize', 14);
grid on;
ax = gca;
ax.XAxisLocation = 'top';
ax.XDir = 'reverse';
ax.YTick = [];
ax.FontSize = 11;

% Save if filename provided
if nargin > 1
    saveas(gcf, [filename, '.eps'], 'epsc');
    saveas(gcf, [filename, '.png']);
    fprintf('CD Diagram saved as %s.eps and %s.png\n', filename, filename);
end

hold off;

end