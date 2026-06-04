%% save_failures.m - Lưu ảnh failure cases cho từng detector

load('D:\study\THI_GIAC_MAY\HW\hw5\hw5b\data_5b\test\label.mat');
testData = objectDetectorTrainingData(gTruth);
n        = height(testData);
allGT    = testData.one_way_sign;
allFiles = testData.imageFilename;

xmlFiles = {'detector_haar.xml', 'detector_hog.xml', 'detector_lbp.xml'};
names    = {'haar', 'hog', 'lbp'};
outDir   = 'report_figures\failures';
if ~exist(outDir, 'dir'), mkdir(outDir); end

for m = 1:3
    det = vision.CascadeObjectDetector(xmlFiles{m});
    det.MergeThreshold = 8;

    saved = 0;
    for i = 1:n
        img   = imread(allFiles{i});
        bboxD = step(det, img);
        gt    = allGT{i};

        if ~isempty(bboxD) && ~isempty(gt)
            iou = max(bboxOverlapRatio(bboxD, gt), [], 'all');
        else
            iou = 0;
        end

        nFP = size(bboxD,1);
        if iou > 0, nFP = nFP - 1; end

        % Lưu: miss (0 detection) hoặc nhiều FP (>=3) hoặc IoU thấp (<0.35)
        is_fail = (size(bboxD,1)==0) || (nFP >= 3) || (iou > 0 && iou < 0.35);
        if ~is_fail, continue; end

        [~, fname] = fileparts(allFiles{i});

        % Xác định loại fail
        if size(bboxD,1) == 0
            fail_type = 'MISS';
        elseif nFP >= 3
            fail_type = sprintf('FP=%d', nFP);
        else
            fail_type = sprintf('IoU=%.2f', iou);
        end

        imgOut = insertShape(img, 'Rectangle', gt, 'Color', 'green', 'LineWidth', 4);
        if ~isempty(bboxD)
            imgOut = insertShape(imgOut, 'Rectangle', bboxD, 'Color', 'red', 'LineWidth', 3);
        end

        fig = figure('Visible','off');
        imshow(imgOut);
        title(sprintf('[%s] %s — %s', upper(names{m}), fname, fail_type), ...
            'FontSize', 10, 'Interpreter', 'none');

        saveName = fullfile(outDir, sprintf('fail_%s_%02d_%s.png', names{m}, i, fail_type));
        exportgraphics(fig, saveName, 'Resolution', 120);
        close(fig);

        fprintf('[%s] Saved: %s (%s)\n', upper(names{m}), fname, fail_type);
        saved = saved + 1;
    end
    fprintf('[%s] Total failures saved: %d\n\n', upper(names{m}), saved);
end

fprintf('Done! Xem ảnh trong: %s\n', outDir);
