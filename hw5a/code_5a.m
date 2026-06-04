%% code_5a.m - Face detection using pre-trained Viola-Jones (FrontalFaceCART)
% Dataset: 18 group photos, 113 labeled faces
% No training needed - uses MATLAB built-in cascade detector

%% === 1. LOAD GROUND TRUTH ===
load('hw5a/data_test/face_label.mat');
testData = objectDetectorTrainingData(gTruth);

n        = height(testData);
allGT    = testData.face;
allFiles = testData.imageFilename;

totalFaces = sum(cellfun(@(x) size(x,1), allGT));
fprintf('Test set: %d images, %d labeled faces\n', n, totalFaces);

%% === 2. DEMO ON ONE IMAGE ===
% Chọn ảnh có nhiều khuôn mặt để demo
demoName = '12_Group_Group_12_Group_Group_12_19.jpg';
demoIdx  = find(contains(allFiles, demoName), 1);
demoImg  = imread(allFiles{demoIdx});
gtBboxes = allGT{demoIdx};

detector_demo = vision.CascadeObjectDetector();  % FrontalFaceCART default
detector_demo.MergeThreshold = 4;

bboxPred = step(detector_demo, demoImg);

imgOut = insertShape(demoImg, 'Rectangle', gtBboxes, 'Color', 'green', 'LineWidth', 3);
if ~isempty(bboxPred)
    imgOut = insertShape(imgOut, 'Rectangle', bboxPred, 'Color', 'red', 'LineWidth', 2);
end
figure('Name', 'Demo - Viola-Jones Face Detection');
imshow(imgOut);
title(sprintf('Viola-Jones  |  Green: GT (%d faces)    Red: Predicted (%d)', ...
    size(gtBboxes,1), size(bboxPred,1)));

% Tính IoU demo
if ~isempty(bboxPred)
    iouMat = bboxOverlapRatio(bboxPred, gtBboxes);
    bestIoU = mean(max(iouMat, [], 2));  % mean best IoU per prediction
else
    bestIoU = 0;
end
fprintf('Demo: GT=%d, Pred=%d, Mean-best-IoU=%.4f\n', ...
    size(gtBboxes,1), size(bboxPred,1), bestIoU);

%% === 3. EVALUATE ON FULL TEST SET (sweep MergeThreshold) ===
mergeThreshValues = [1 2 3 4 5 8 12 20 30];
precisions = zeros(length(mergeThreshValues), 1);
recalls    = zeros(length(mergeThreshValues), 1);
fpPerImg   = zeros(length(mergeThreshValues), 1);

for k = 1:length(mergeThreshValues)
    det = vision.CascadeObjectDetector();
    det.MergeThreshold = mergeThreshValues(k);
    tp = 0; fp = 0; fn = 0;

    for i = 1:n
        img   = imread(allFiles{i});
        bboxD = step(det, img);
        gt    = allGT{i};
        matched = false(size(gt,1), 1);

        if ~isempty(bboxD)
            for d = 1:size(bboxD,1)
                iouVals = bboxOverlapRatio(bboxD(d,:), gt);
                [maxIoU, idx] = max(iouVals);
                if maxIoU >= 0.4 && ~matched(idx)
                    tp = tp + 1; matched(idx) = true;
                else
                    fp = fp + 1;
                end
            end
        end
        fn = fn + sum(~matched);
    end

    precisions(k) = tp / max(tp+fp, 1);
    recalls(k)    = tp / max(tp+fn, 1);
    fpPerImg(k)   = fp / n;
    fprintf('MergeThresh=%2d | P=%.3f  R=%.3f  FP/img=%.2f\n', ...
        mergeThreshValues(k), precisions(k), recalls(k), fpPerImg(k));
end

%% === 4. COMPUTE AP AND BEST OPERATING POINT ===
[recallsSorted, idx] = sort(recalls);
precisionsSorted = precisions(idx);

% PASCAL VOC AP: thêm anchor (0,1) và (1,0) để tính đủ diện tích
recallsFull    = [0; recallsSorted; 1];
precisionsFull = [1; precisionsSorted; 0];
AP = trapz(recallsFull, precisionsFull);
fprintf('\nAP (Viola-Jones Face, PASCAL VOC): %.4f\n', AP);

% Best F1
f1scores = 2 * precisions .* recalls ./ max(precisions + recalls, 1e-6);
[bestF1, bestIdx] = max(f1scores);
fprintf('Best F1=%.4f at MergeThreshold=%d (P=%.4f, R=%.4f, FP/img=%.2f)\n', ...
    bestF1, mergeThreshValues(bestIdx), precisions(bestIdx), recalls(bestIdx), fpPerImg(bestIdx));

%% === 5. PR CURVE ===
figure('Name', 'PR Curve - Viola-Jones Face');
plot(recallsFull, precisionsFull, 'b-o', 'LineWidth', 2);
xlabel('Recall'); ylabel('Precision');
title(sprintf('PR Curve - Viola-Jones FrontalFaceCART  (AP = %.4f)', AP));
xlim([0 1]); ylim([0 1]); grid on;

%% === 6. DEMO GRID - show all 18 images with GT and predictions ===
% (Optional - uncomment to run)
% detector_grid = vision.CascadeObjectDetector();
% detector_grid.MergeThreshold = mergeThreshValues(bestIdx);
% figure('Name', 'All Test Images');
% for i = 1:n
%     img = imread(allFiles{i});
%     bboxD = step(detector_grid, img);
%     gt = allGT{i};
%     imgOut = insertShape(img, 'Rectangle', gt, 'Color', 'green', 'LineWidth', 3);
%     if ~isempty(bboxD)
%         imgOut = insertShape(imgOut, 'Rectangle', bboxD, 'Color', 'red', 'LineWidth', 2);
%     end
%     subplot(3,6,i); imshow(imgOut);
%     title(sprintf('GT=%d P=%d', size(gt,1), size(bboxD,1)), 'FontSize', 7);
% end

%% === 7. SAVE RESULTS ===
results_5a = struct( ...
    'AP',              AP, ...
    'precisions',      precisions, ...
    'recalls',         recalls, ...
    'fpPerImg',        fpPerImg, ...
    'mergeThreshValues', mergeThreshValues, ...
    'bestF1',          bestF1, ...
    'bestMergeThresh', mergeThreshValues(bestIdx), ...
    'bestPrecision',   precisions(bestIdx), ...
    'bestRecall',      recalls(bestIdx), ...
    'bestFpPerImg',    fpPerImg(bestIdx), ...
    'demoIoU',         bestIoU, ...
    'totalFaces',      totalFaces, ...
    'nImages',         n);

save('hw5a/results_5a.mat', 'results_5a');
fprintf('Saved results_5a.mat\n');
