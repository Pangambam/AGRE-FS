% --- Convert CSV to .mat ---
data = readtable('qsar.csv');  % Or readmatrix() for numerical data

% Assuming the LAST column is the target
X = table2array(data(:, 1:end-1));  % All columns except last = features
y = table2array(data(:, end));       % Last column = target

% Ensure y is a column vector
if size(y, 1) < size(y, 2)
    y = y';
end

% Save to .mat format
save('qsar.mat', 'X', 'y');