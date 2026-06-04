%% code_compare.m - Compare Haar, HOG, LBP cascade detector results

%% === 1. LOAD RESULTS ===
load('results_haar.mat');
load('results_hog.mat');
load('results_lbp.mat');

%% === 2. PR CURVES - ALL ON ONE PLOT ===
figure('Name', 'PR Curve Comparison');
plot(results_haar.recalls, results_haar.precisions, 'b-o', 'LineWidth', 2); hold on;
plot(results_hog.recalls,  results_hog.precisions,  'r-s', 'LineWidth', 2);
plot(results_lbp.recalls,  results_lbp.precisions,  'g-^', 'LineWidth', 2);
xlabel('Recall'); ylabel('Precision');
title('PR Curve Comparison - Haar vs HOG vs LBP');
legend(sprintf('Haar (AP=%.4f)', results_haar.AP), ...
       sprintf('HOG  (AP=%.4f)', results_hog.AP), ...
       sprintf('LBP  (AP=%.4f)', results_lbp.AP), ...
       'Location', 'southwest');
xlim([0 1]); ylim([0 1]); grid on;

%% === 3. AP BAR CHART ===
figure('Name', 'AP Comparison');
b = bar([results_haar.AP, results_hog.AP, results_lbp.AP]);
b.FaceColor = 'flat';
b.CData = [0 0 1; 1 0 0; 0 0.7 0];
set(gca, 'XTickLabel', {'Haar', 'HOG', 'LBP'});
ylabel('Average Precision (AP)');
title('AP Comparison - Haar vs HOG vs LBP');
ylim([0 1]); grid on;

%% === 4. TRAIN TIME BAR CHART ===
figure('Name', 'Train Time Comparison');
b2 = bar([results_haar.trainTime, results_hog.trainTime, results_lbp.trainTime]);
b2.FaceColor = 'flat';
b2.CData = [0 0 1; 1 0 0; 0 0.7 0];
set(gca, 'XTickLabel', {'Haar', 'HOG', 'LBP'});
ylabel('Train Time (seconds)');
title('Train Time Comparison - Haar vs HOG vs LBP');
grid on;

%% === 5. SUMMARY TABLE ===
Feature   = {'Haar'; 'HOG'; 'LBP'};
AP        = [results_haar.AP;        results_hog.AP;        results_lbp.AP];
TrainTime = [results_haar.trainTime; results_hog.trainTime; results_lbp.trainTime];
Demo_IoU  = [results_haar.bestIoU;   results_hog.bestIoU;   results_lbp.bestIoU];
T = table(Feature, AP, TrainTime, Demo_IoU);
disp('=== Summary ===');
disp(T);
