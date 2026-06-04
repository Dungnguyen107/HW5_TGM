%% save_figures.m - Generate and save all figures for report

figDir = 'report_figures';
if ~exist(figDir, 'dir'), mkdir(figDir); end

load('results_haar.mat');
load('results_hog.mat');
load('results_lbp.mat');

load('D:\study\THI_GIAC_MAY\HW\hw5\hw5b\data_5b\test\label.mat');
testData = objectDetectorTrainingData(gTruth);
demoName = 'images (18).png';
demoIdx  = find(contains(testData.imageFilename, demoName), 1);
demoImg  = imread('D:\study\THI_GIAC_MAY\HW\hw5\hw5b\data_5b\test\images (18).png');
gtBboxes = testData.one_way_sign{demoIdx};

%% --- Demo images for each feature type ---
xmlFiles = {'detector_haar.xml', 'detector_hog.xml', 'detector_lbp.xml'};
names    = {'Haar', 'HOG', 'LBP'};
colors   = {'blue', 'red', 'green'};

for k = 1:3
    det = vision.CascadeObjectDetector(xmlFiles{k});
    det.MergeThreshold = 8;
    bboxPred = step(det, demoImg);

    imgOut = insertShape(demoImg, 'Rectangle', gtBboxes, ...
        'Color', 'green', 'LineWidth', 4);
    if ~isempty(bboxPred)
        imgOut = insertShape(imgOut, 'Rectangle', bboxPred, ...
            'Color', 'red', 'LineWidth', 3);
    end

    fig = figure('Visible', 'off');
    imshow(imgOut);
    title(sprintf('%s  |  Xanh: Ground Truth    Đỏ: Dự đoán', names{k}), ...
        'FontSize', 12, 'FontWeight', 'bold');
    exportgraphics(fig, fullfile(figDir, sprintf('demo_%s.png', lower(names{k}))), ...
        'Resolution', 150);
    close(fig);
    fprintf('Saved demo_%s.png\n', lower(names{k}));
end

%% --- PR curve riêng từng loại ---
lineStyles = {'b-o', 'r-o', 'g-o'};
results = {results_haar, results_hog, results_lbp};

for k = 1:3
    r = results{k};
    fig = figure('Visible', 'off');
    plot(r.recalls, r.precisions, lineStyles{k}, 'LineWidth', 2);
    xlabel('Recall', 'FontSize', 12);
    ylabel('Precision', 'FontSize', 12);
    title(sprintf('PR Curve - %s  (AP = %.4f)', names{k}, r.AP), ...
        'FontSize', 12, 'FontWeight', 'bold');
    xlim([0 1]); ylim([0 1]); grid on;
    exportgraphics(fig, fullfile(figDir, sprintf('pr_%s.png', lower(names{k}))), ...
        'Resolution', 150);
    close(fig);
    fprintf('Saved pr_%s.png\n', lower(names{k}));
end

%% --- PR curve tổng hợp ---
fig = figure('Visible', 'off');
plot(results_haar.recalls, results_haar.precisions, 'b-o', 'LineWidth', 2); hold on;
plot(results_hog.recalls,  results_hog.precisions,  'r-s', 'LineWidth', 2);
plot(results_lbp.recalls,  results_lbp.precisions,  'g-^', 'LineWidth', 2);
xlabel('Recall', 'FontSize', 12);
ylabel('Precision', 'FontSize', 12);
title('So sánh PR Curve - Haar vs HOG vs LBP', 'FontSize', 12, 'FontWeight', 'bold');
legend(sprintf('Haar (AP=%.4f)', results_haar.AP), ...
       sprintf('HOG  (AP=%.4f)', results_hog.AP), ...
       sprintf('LBP  (AP=%.4f)', results_lbp.AP), ...
       'Location', 'southwest', 'FontSize', 10);
xlim([0 1]); ylim([0 1]); grid on;
exportgraphics(fig, fullfile(figDir, 'pr_comparison.png'), 'Resolution', 150);
close(fig);
fprintf('Saved pr_comparison.png\n');

%% --- AP bar chart ---
fig = figure('Visible', 'off');
b = bar([results_haar.AP, results_hog.AP, results_lbp.AP]);
b.FaceColor = 'flat';
b.CData = [0 0.4 0.8; 0.85 0.2 0.2; 0.2 0.7 0.2];
set(gca, 'XTickLabel', {'Haar', 'HOG', 'LBP'}, 'FontSize', 12);
ylabel('Average Precision (AP)', 'FontSize', 12);
title('So sánh AP - Haar vs HOG vs LBP', 'FontSize', 12, 'FontWeight', 'bold');
ylim([0 1]); grid on;
% Thêm giá trị lên bar
apVals = [results_haar.AP, results_hog.AP, results_lbp.AP];
for i = 1:3
    text(i, apVals(i)+0.02, sprintf('%.4f', apVals(i)), ...
        'HorizontalAlignment', 'center', 'FontSize', 11, 'FontWeight', 'bold');
end
exportgraphics(fig, fullfile(figDir, 'ap_comparison.png'), 'Resolution', 150);
close(fig);
fprintf('Saved ap_comparison.png\n');

%% --- Train time bar chart ---
fig = figure('Visible', 'off');
b2 = bar([results_haar.trainTime, results_hog.trainTime, results_lbp.trainTime]);
b2.FaceColor = 'flat';
b2.CData = [0 0.4 0.8; 0.85 0.2 0.2; 0.2 0.7 0.2];
set(gca, 'XTickLabel', {'Haar', 'HOG', 'LBP'}, 'FontSize', 12);
ylabel('Thời gian huấn luyện (giây)', 'FontSize', 12);
title('So sánh thời gian huấn luyện', 'FontSize', 12, 'FontWeight', 'bold');
grid on;
tVals = [results_haar.trainTime, results_hog.trainTime, results_lbp.trainTime];
for i = 1:3
    text(i, tVals(i)+1, sprintf('%.1fs', tVals(i)), ...
        'HorizontalAlignment', 'center', 'FontSize', 11, 'FontWeight', 'bold');
end
exportgraphics(fig, fullfile(figDir, 'traintime_comparison.png'), 'Resolution', 150);
close(fig);
fprintf('Saved traintime_comparison.png\n');

fprintf('\nTất cả hình đã lưu vào thư mục: %s\n', figDir);
