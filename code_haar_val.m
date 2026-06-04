%% code_haar_val.m - Evaluate Haar detector on VALIDATION SET (parameter tuning phase)
% Dùng để chọn params trước khi chạy final evaluation trên test set.
% Khi chốt params, chạy code_haar.m (dùng test set) để lấy số liệu final.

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

%% === 3. TRAIN DETECTOR (reuse existing XML if available) ===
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

%% === 4. LOAD VALIDATION SET ===
load('data_5b/val/val_label.mat');
valData = objectDetectorTrainingData(gTruth);

n        = height(valData);
allGT    = valData.one_way_sign;
allFiles = valData.imageFilename;

fprintf('Validation set: %d images\n', n);

%% === 5. EVALUATE ON VALIDATION SET ===
minNeighborValues = [1 2 3 5 8 12 20 30];
precisions = zeros(length(minNeighborValues), 1);
recalls    = zeros(length(minNeighborValues), 1);

for k = 1:length(minNeighborValues)
    det = vision.CascadeObjectDetector(outputXML);
    det.MergeThreshold = minNeighborValues(k);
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
end

[recalls, idx] = sort(recalls);
precisions = precisions(idx);
AP_val = trapz(recalls, precisions);
fprintf('AP_val (Haar): %.4f\n', AP_val);

figure('Name', 'PR Curve VAL - Haar');
plot(recalls, precisions, 'b-o', 'LineWidth', 2);
xlabel('Recall'); ylabel('Precision');
title(sprintf('PR Curve VAL - Haar  (AP = %.4f)', AP_val));
xlim([0 1]); ylim([0 1]); grid on;

%% === 6. SAVE VALIDATION RESULTS ===
results_haar_val = struct('AP', AP_val, 'precisions', precisions, 'recalls', recalls);
save('results_haar_val.mat', 'results_haar_val');
fprintf('Saved results_haar_val.mat\n');
fprintf('\n--- Params used: FalseAlarmRate=0.3, NumCascadeStages=8, NegativeSamplesFactor=2 ---\n');
fprintf('If satisfied, run code_haar.m for final evaluation on test set.\n');
