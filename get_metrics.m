%% get_metrics.m - Tính Best Precision, Recall, F1 cho từng detector

load('D:\study\THI_GIAC_MAY\HW\hw5\hw5b\data_5b\test\label.mat');
testData = objectDetectorTrainingData(gTruth);
n        = height(testData);
allGT    = testData.one_way_sign;
allFiles = testData.imageFilename;

xmlFiles  = {'detector_haar.xml', 'detector_hog.xml', 'detector_lbp.xml'};
names     = {'Haar', 'HOG', 'LBP'};
thresholds = [1 2 3 5 8 12 20 30];

fprintf('%-6s  %-6s  %-6s  %-6s  %-8s  %-10s\n', ...
    'Model', 'P', 'R', 'F1', 'Thresh', 'AvgFP/img');
fprintf('%s\n', repmat('-', 1, 60));

for m = 1:3
    best_f1 = 0;
    best_p = 0; best_r = 0; best_t = 0;

    total_fp_all = zeros(length(thresholds), 1);

    for ki = 1:length(thresholds)
        det = vision.CascadeObjectDetector(xmlFiles{m});
        det.MergeThreshold = thresholds(ki);
        tp = 0; fp = 0; fn = 0;
        total_fp = 0;

        for i = 1:n
            img   = imread(allFiles{i});
            bboxD = step(det, img);
            gt    = allGT{i};
            matched = false(size(gt,1), 1);

            if ~isempty(bboxD)
                total_fp = total_fp + size(bboxD,1);
                for d = 1:size(bboxD,1)
                    iouVals = bboxOverlapRatio(bboxD(d,:), gt);
                    [maxIoU, idx] = max(iouVals);
                    if maxIoU >= 0.4 && ~matched(idx)
                        tp = tp + 1;
                        matched(idx) = true;
                        total_fp = total_fp - 1;
                    else
                        fp = fp + 1;
                    end
                end
            end
            fn = fn + sum(~matched);
        end

        P  = tp / max(tp+fp, 1);
        R  = tp / max(tp+fn, 1);
        F1 = 2*P*R / max(P+R, 1e-6);
        total_fp_all(ki) = total_fp;

        if F1 > best_f1
            best_f1 = F1;
            best_p  = P;
            best_r  = R;
            best_t  = thresholds(ki);
        end
    end

    avg_fp = mean(total_fp_all) / n;
    fprintf('%-6s  %-6.4f  %-6.4f  %-6.4f  %-8d  %-10.2f\n', ...
        names{m}, best_p, best_r, best_f1, best_t, avg_fp);
end
