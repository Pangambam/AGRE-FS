function [selected_features, acc] = ga_fs(X, y)
% GA_FS: Genetic Algorithm for feature selection (Simplified, Stable)

num_feat = size(X, 2);
num_samples = size(X, 1);

fprintf('  GA: Starting Genetic Algorithm on %d features...\n', num_feat);

% --- Set minimum features to select ---
MIN_FEATURES = max(2, round(num_feat * 0.1));
fprintf('  GA: Minimum features to select: %d\n', MIN_FEATURES);

% --- Fitness function with penalty ---
function fitness_value = compute_fitness(subset)
    selected_idx = find(subset > 0.5);
    num_selected = length(selected_idx);
    
    % Strict penalty: force at least MIN_FEATURES
    if num_selected < MIN_FEATURES
        fitness_value = 1.0;  % Worst possible fitness
        return;
    end
    
    % Evaluate classifier
    try
        acc = evaluate_classifier(X(:, selected_idx), y, 'linear_svm');
        if isnan(acc) || acc < 0 || acc > 1
            fitness_value = 1.0;
            return;
        end
        fitness_value = 1 - acc;
    catch
        fitness_value = 1.0;
        return;
    end
    
    % Small parsimony penalty
    feature_ratio = num_selected / num_feat;
    fitness_value = fitness_value + feature_ratio * 0.01;
    fitness_value = max(0, min(1, fitness_value));
end

% --- GA options (SIMPLE, uses only standard options) ---
options = optimoptions('ga', ...
    'PopulationSize', 20, ...
    'MaxGenerations', 50, ...
    'EliteCount', 2, ...
    'CrossoverFraction', 0.8, ...
    'Display', 'off', ...
    'UseParallel', false);

try
    fprintf('  GA: Running optimization (max %d generations)...\n', options.MaxGenerations);
    
    % Run GA (no custom initial population to avoid version issues)
    [sol, ~, exitflag] = ga(@compute_fitness, num_feat, [], [], [], [], ...
                  zeros(1, num_feat), ones(1, num_feat), [], options);
    
    % Display exit status
    switch exitflag
        case 1,  fprintf('  GA: Converged to a solution.\n');
        case 0,  fprintf('  GA: Max generations exceeded.\n');
        case -2, fprintf('  GA: No feasible point found.\n');
        otherwise, fprintf('  GA: Exit flag = %d\n', exitflag);
    end
    
    selected_features = find(sol > 0.5);
    
    % Force at least MIN_FEATURES
    if isempty(selected_features)
        fprintf('  GA: No features selected. Forcing selection of top %d by magnitude.\n', MIN_FEATURES);
        [~, idx] = sort(sol, 'descend');
        selected_features = idx(1:min(MIN_FEATURES, num_feat));
    end
    
    fprintf('  GA: Final selected features: %d\n', length(selected_features));
    
catch ME
    fprintf('  GA: ERROR - %s\n', ME.message);
    fprintf('  GA: Falling back to random selection.\n');
    selected_features = randperm(num_feat, min(MIN_FEATURES, num_feat));
end

% --- Final evaluation ---
fprintf('  GA: Evaluating final subset on full data...\n');
acc = evaluate_classifier(X(:, selected_features), y, 'linear_svm');
fprintf('  GA: Final Accuracy: %.4f\n', acc);

end