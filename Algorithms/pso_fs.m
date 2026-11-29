function [selected_features, acc] = pso_fs(X, y)
% PSO_FS: Particle Swarm Optimization (With Safety Checks)
% Prevents evaluation of empty feature subsets

num_feat = size(X, 2);

fprintf('  PSO: Starting Particle Swarm Optimization on %d features...\n', num_feat);

% --- Fitness function with SAFETY CHECK ---
fitness = @(position) compute_fitness(position, X, y);

% PSO Parameters
num_particles = 20;
max_iter = 50;
w = 0.7; c1 = 1.5; c2 = 1.5;

fprintf('  PSO: Population: %d, Max iterations: %d\n', num_particles, max_iter);

% Initialize
positions = rand(num_particles, num_feat);
velocities = rand(num_particles, num_feat) * 0.1;
pbest_positions = positions;
pbest_scores = zeros(num_particles, 1);
gbest_score = inf;
gbest_position = zeros(1, num_feat);

% --- Evaluate initial population (with safety) ---
fprintf('  PSO: Evaluating initial population...\n');
for p = 1:num_particles
    pbest_scores(p) = fitness(positions(p, :));
end

[gbest_score, gbest_idx] = min(pbest_scores);
gbest_position = positions(gbest_idx, :);

% Print initial best
init_feat_count = sum(gbest_position > 0.5);
fprintf('  PSO: Initial best fitness: %.4f, Features: %d\n', gbest_score, init_feat_count);

% Main PSO loop
fprintf('  PSO: Running optimization (max %d iterations)...\n', max_iter);
for iter = 1:max_iter
    
    % 1. Velocity and Position Update
    for p = 1:num_particles
        r1 = rand(1, num_feat);
        r2 = rand(1, num_feat);
        velocities(p, :) = w * velocities(p, :) + ...
                           c1 * r1 .* (pbest_positions(p, :) - positions(p, :)) + ...
                           c2 * r2 .* (gbest_position - positions(p, :));
        positions(p, :) = max(0, min(1, positions(p, :) + velocities(p, :)));
    end
    
    % 2. Evaluate ALL particles (with safety)
    scores = zeros(num_particles, 1);
    for p = 1:num_particles
        scores(p) = fitness(positions(p, :));
    end
    
    % 3. Update pbest and gbest
    for p = 1:num_particles
        if scores(p) < pbest_scores(p)
            pbest_scores(p) = scores(p);
            pbest_positions(p, :) = positions(p, :);
        end
        if scores(p) < gbest_score
            gbest_score = scores(p);
            gbest_position = positions(p, :);
        end
    end
    
    % --- Display progress every 5 iterations ---
    if mod(iter, 5) == 0 || iter == max_iter
        best_feat_count = sum(gbest_position > 0.5);
        fprintf('  PSO: Iter %3d | Best Fitness: %.4f | Features Selected: %d\n', ...
                iter, gbest_score, best_feat_count);
    end
end

fprintf('  PSO: Optimization completed.\n');

% --- Select features (FORCE at least 1 feature) ---
selected_features = find(gbest_position > 0.5);
if isempty(selected_features)
    fprintf('  PSO: No features selected. Forcing selection of top 3 features by magnitude.\n');
    [~, idx] = sort(gbest_position, 'descend');
    selected_features = idx(1:min(3, num_feat));
end

fprintf('  PSO: Final selected features: %d\n', length(selected_features));

% --- Final evaluation ---
fprintf('  PSO: Evaluating final subset on full data...\n');
acc = evaluate_classifier(X(:, selected_features), y, 'linear_svm');
fprintf('  PSO: Final Accuracy: %.4f\n', acc);

end

% =========================================================================
% FITNESS FUNCTION WITH SAFETY CHECK
% =========================================================================
function fitness_value = compute_fitness(position, X, y)
    % --- Select features ---
    selected_idx = find(position > 0.5);
    num_selected = length(selected_idx);
    
    % --- SAFETY CHECK: If 0 features selected, return WORST fitness ---
    if num_selected == 0
        fitness_value = 1.0;  % Worst possible (cannot be bypassed)
        return;
    end
    
    % --- If 1 feature selected, still evaluate but with penalty ---
    % (This is allowed but may be suboptimal)
    
    % --- Evaluate classifier ---
    try
        acc = evaluate_classifier(X(:, selected_idx), y, 'linear_svm');
        
        % Check for invalid accuracy
        if isnan(acc) || acc < 0 || acc > 1
            fitness_value = 1.0;
            return;
        end
        
        % Fitness = 1 - accuracy (we want to minimize)
        fitness_value = 1 - acc;
        
    catch
        % If evaluation fails, return worst fitness
        fitness_value = 1.0;
        return;
    end
    
    % --- Small penalty for selecting too many features ---
    % (Encourages parsimony but not forced)
    num_feat = size(X, 2);
    feature_ratio = num_selected / num_feat;
    fitness_value = fitness_value + feature_ratio * 0.02;
    
    % --- Clamp to [0, 1] ---
    fitness_value = max(0, min(1, fitness_value));
end