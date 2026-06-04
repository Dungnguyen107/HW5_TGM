%% code_haar.m - Train and evaluate cascade detector using Haar features

%% === 1. LOAD POSITIVE INSTANCES ===
posDir = fullfile('data_5b', 'train', 'positive');
imds   = imageDatastore(posDir);

bboxes = cell(numel(imds.Files), 1);
for i = 1:numel(imds.Files)
    info = imfinfo(imds.Files{i});
    px   = round(info.Width  * 0.10);
    py   = round(info.Height * 0.10);
    bboxes{i} = [px py info.Width-2*px info.Height-2*py];
end
blds = boxLabelDatastore(table(bboxes, 'VariableNames', {'one_way_sign'}));
positiveInstances = combine(imds, blds);

%% === 2. LOAD NEGATIVE IMAGES ===
negDir = fullfile('data_5b', 'train', 'negative');

%% === 3. TRAIN DETECTOR ===
outputXML = 'detector_haar.xml';
if ~isfile(outputXML)
    tic;
    trainCascadeObjectDetector(outputXML, positiveInstances, negDir, ...
        'FalseAlarmRate',        0.3, ...
        'NumCascadeStages',      8, ...
        'NegativeSamplesFactor', 2, ...
        'FeatureType',           'Haar');
    trainTime = toc;
    fprintf('Train time: %.1f s\n', trainTime);
    save('traintime_haar.mat', 'trainTime');
else
    fprintf('detector_haar.xml found, skipping training.\n');
    load('traintime_haar.mat');
end

%% === 4. DEMO ON ONE TEST IMAGE ===
detector = vision.CascadeObjectDetector(outputXML);
detector.MergeThreshold = 8;

demoImg  = imread('D:\study\THI_GIAC_MAY\HW\hw5\hw5b\data_5b\test\images (18).png');
load('D:\study\THI_GIAC_MAY\HW\hw5\hw5b\data_5b\test\label.mat');
testData = objectDetectorTrainingData(gTruth);

% Tìm đúng ground truth cho ảnh demo
demoName = 'images (18).png';
demoIdx  = find(contains(testData.imageFilename, demoName), 1);
gtBboxes = testData.one_way_sign{demoIdx};

bboxPred = step(detector, demoImg);

imgOut = insertShape(demoImg, 'Rectangle', gtBboxes, 'Color', 'green', 'LineWidth', 3);
if ~isempty(bboxPred)
    imgOut = insertShape(imgOut, 'Rectangle', bboxPred, 'Color', 'red', 'LineWidth', 2);
end
figure('Name', 'Demo - Haar');
imshow(imgOut);
title('Haar  |  Green: Ground Truth    Red: Predicted');

if ~isempty(bboxPred)
    bestIoU = max(bboxOverlapRatio(bboxPred, gtBboxes), [], 'all');
else
    bestIoU = 0;
end
fprintf('Demo IoU: %.4f\n', bestIoU);

%% === 5. EVALUATE ON FULL TEST SET ===
n        = height(testData);
allGT    = testData.one_way_sign;
allFiles = testData.imageFilename;

minNeighborValues = [1 2 3 5 8 12 20 30];
precisions = zeros(length(minNeighborValues), 1);
recalls    = zeros(length(minNeighborValues), 1);

for k = 1:length(minNeighborValues)
    det = vision.CascadeObjectDetector(outputXML);
    det.MergeThreshold = minNeighborValues(k);
    tp = 0; fp = 0; fn = 0;

    for i = 1:n
        img     = imread(allFiles{i});
        bboxD   = step(det, img);
        gt      = allGT{i};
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
end

[recalls, idx] = sort(recalls);
precisions = precisions(idx);
AP = trapz(recalls, precisions);
fprintf('AP (Haar): %.4f\n', AP);

figure('Name', 'PR Curve - Haar');
plot(recalls, precisions, 'b-o', 'LineWidth', 2);
xlabel('Recall'); ylabel('Precision');
title(sprintf('PR Curve - Haar  (AP = %.4f)', AP));
xlim([0 1]); ylim([0 1]); grid on;

%% === 6. SAVE RESULTS ===
results_haar = struct('AP', AP, 'precisions', precisions, 'recalls', recalls, ...
                      'trainTime', trainTime, 'bestIoU', bestIoU);
save('results_haar.mat', 'results_haar');
fprintf('Saved results_haar.mat\n');
