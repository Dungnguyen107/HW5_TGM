%% save_figures_5a.m - Save figures for hw5a report
% Run from hw5b/ directory. Requires results_5a.mat to exist.

outDir = 'hw5a/report_figures';
if ~exist(outDir, 'dir'), mkdir(outDir); end

load('hw5a/data_test/face_label.mat');
testData = objectDetectorTrainingData(gTruth);
n        = height(testData);
allGT    = testData.face;
allFiles = testData.imageFilename;

BEST_THRESH = 5;   % best F1 operating point

%% --- 1. PR CURVE ---
load('hw5a/results_5a.mat');
r = results_5a;

recallsSorted    = sort(r.recalls);
precisionsSorted = r.precisions(ismember(r.recalls, recallsSorted));
% rebuild sorted properly
[recallsSorted, sidx] = sort(r.recalls);
precisionsSorted = r.precisions(sidx);
recallsFull    = [0; recallsSorted; 1];
precisionsFull = [1; precisionsSorted; 0];

fig = figure('Visible','off');
plot(recallsFull, precisionsFull, 'b-o', 'LineWidth', 2, 'MarkerFaceColor','b');
xlabel('Recall'); ylabel('Precision');
title(sprintf('PR Curve — Viola-Jones FrontalFaceCART  (AP = %.4f)', r.AP));
xlim([0 1]); ylim([0 1]); grid on;
exportgraphics(fig, fullfile(outDir, 'pr_curve_5a.png'), 'Resolution', 150);
close(fig);
fprintf('[saved] pr_curve_5a.png\n');

%% --- 2. DEMO IMAGE (ảnh _19.jpg, 9 faces) ---
demoName = '12_Group_Group_12_Group_Group_12_19.jpg';
demoIdx  = find(contains(allFiles, demoName), 1);
demoImg  = imread(allFiles{demoIdx});
gtBboxes = allGT{demoIdx};

det = vision.CascadeObjectDetector();
det.MergeThreshold = BEST_THRESH;
bboxPred = step(det, demoImg);

imgOut = insertShape(demoImg, 'Rectangle', gtBboxes, 'Color', 'green', 'LineWidth', 3);
if ~isempty(bboxPred)
    imgOut = insertShape(imgOut, 'Rectangle', bboxPred, 'Color', 'red', 'LineWidth', 2);
end
imgOut = insertText(imgOut, [5 5], ...
    sprintf('GT=%d  Pred=%d  MergeThresh=%d', size(gtBboxes,1), size(bboxPred,1), BEST_THRESH), ...
    'FontSize', 16, 'BoxColor', 'white', 'TextColor', 'black');

fig = figure('Visible','off');
imshow(imgOut);
title('Demo — Green: Ground Truth   Red: Predicted');
exportgraphics(fig, fullfile(outDir, 'demo_5a.png'), 'Resolution', 150);
close(fig);
fprintf('[saved] demo_5a.png\n');

%% --- 3. MergeThreshold COMPARISON (same image, 3 thresholds) ---
threshs = [1, BEST_THRESH, 12];
labels  = {'MergeThresh=1 (many FP)', 'MergeThresh=5 (best F1)', 'MergeThresh=12 (high P)'};
fig = figure('Visible','off', 'Position', [0 0 1400 420]);
for t = 1:3
    det2 = vision.CascadeObjectDetector();
    det2.MergeThreshold = threshs(t);
    bp = step(det2, demoImg);
    im2 = insertShape(demoImg, 'Rectangle', gtBboxes, 'Color', 'green', 'LineWidth', 3);
    if ~isempty(bp)
        im2 = insertShape(im2, 'Rectangle', bp, 'Color', 'red', 'LineWidth', 2);
    end
    subplot(1,3,t); imshow(im2);
    title(sprintf('%s\nPred=%d', labels{t}, size(bp,1)), 'FontSize', 9);
end
sgtitle('Ảnh hưởng của MergeThreshold — Green: GT   Red: Predicted');
exportgraphics(fig, fullfile(outDir, 'mergethresh_compare_5a.png'), 'Resolution', 150);
close(fig);
fprintf('[saved] mergethresh_compare_5a.png\n');

%% --- 4. TÌM VÀ LƯU FAILURE CASES ---
det_best = vision.CascadeObjectDetector();
det_best.MergeThreshold = BEST_THRESH;

miss_img = []; miss_gt = []; miss_pred = []; miss_fn = 0;
fp_img   = []; fp_gt   = []; fp_pred   = []; fp_nfp  = 0;

for i = 1:n
    img   = imread(allFiles{i});
    bboxD = step(det_best, img);
    gt    = allGT{i};
    matched = false(size(gt,1), 1);
    nfp = 0;

    if ~isempty(bboxD)
        for d = 1:size(bboxD,1)
            iouVals = bboxOverlapRatio(bboxD(d,:), gt);
            [maxIoU, idx] = max(iouVals);
            if maxIoU >= 0.4 && ~matched(idx)
                matched(idx) = true;
            else
                nfp = nfp + 1;
            end
        end
    end
    fn = sum(~matched);

    % Lấy ảnh có nhiều miss nhất
    if fn > miss_fn
        miss_fn = fn; miss_img = img;
        miss_gt = gt; miss_pred = bboxD;
    end
    % Lấy ảnh có FP nhất
    if nfp > fp_nfp
        fp_nfp = nfp; fp_img = img;
        fp_gt = gt; fp_pred = bboxD;
    end
end

% Save MISS case
if ~isempty(miss_img)
    imgOut = insertShape(miss_img, 'Rectangle', miss_gt, 'Color', 'green', 'LineWidth', 3);
    if ~isempty(miss_pred)
        imgOut = insertShape(imgOut, 'Rectangle', miss_pred, 'Color', 'red', 'LineWidth', 2);
    end
    imgOut = insertText(imgOut, [5 5], sprintf('MISS: %d faces not detected', miss_fn), ...
        'FontSize', 14, 'BoxColor', 'yellow', 'TextColor', 'black');
    fig = figure('Visible','off'); imshow(imgOut);
    title(sprintf('Failure — MISS (%d FN)   Green: GT   Red: Predicted', miss_fn));
    exportgraphics(fig, fullfile(outDir, 'fail_miss_5a.png'), 'Resolution', 150);
    close(fig);
    fprintf('[saved] fail_miss_5a.png  (FN=%d)\n', miss_fn);
end

% Save FP case
if ~isempty(fp_img) && fp_nfp > 0
    imgOut = insertShape(fp_img, 'Rectangle', fp_gt, 'Color', 'green', 'LineWidth', 3);
    if ~isempty(fp_pred)
        imgOut = insertShape(imgOut, 'Rectangle', fp_pred, 'Color', 'red', 'LineWidth', 2);
    end
    imgOut = insertText(imgOut, [5 5], sprintf('FP: %d false detections', fp_nfp), ...
        'FontSize', 14, 'BoxColor', 'yellow', 'TextColor', 'black');
    fig = figure('Visible','off'); imshow(imgOut);
    title(sprintf('Failure — False Positive (%d FP)   Green: GT   Red: Predicted', fp_nfp));
    exportgraphics(fig, fullfile(outDir, 'fail_fp_5a.png'), 'Resolution', 150);
    close(fig);
    fprintf('[saved] fail_fp_5a.png  (FP=%d)\n', fp_nfp);
end

fprintf('\nAll figures saved to %s/\n', outDir);
