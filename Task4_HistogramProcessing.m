%% =========================================================
%  TASK 4: Image Enhancement – Histogram Processing
%  Project: Human Detection Using Image Processing
%  Vidyalankar Institute of Technology | MVRP Lab Week 4
%  =========================================================
%  Concepts: Histogram computation, Equalization, CLAHE
% ==========================================================

clc; clear; close all;

%% --- Load Image ---
imgPath = 'human.jpg';
if ~isfile(imgPath)
    fprintf('[INFO] Image not found. Using synthetic test image.\n');
    img = createSyntheticHuman();
else
    img = imread(imgPath);
end

imgGray = rgb2gray(img);

fprintf('=== Task 4: Histogram Processing ===\n');
fprintf('Image Size: %d x %d\n\n', size(imgGray,1), size(imgGray,2));

%% --- 1. Compute & Plot Histogram ---
[counts, binLocations] = imhist(imgGray, 256);

fprintf('Histogram Statistics:\n');
fprintf('  Mean pixel value    : %.2f\n', mean(imgGray(:)));
fprintf('  Std deviation       : %.2f\n', std(double(imgGray(:))));
fprintf('  Min / Max intensity : %d / %d\n\n', min(imgGray(:)), max(imgGray(:)));

%% --- 2. Histogram Equalization (Global) ---
imgHE = histeq(imgGray);

%% --- 3. Adaptive Histogram Equalization – CLAHE ---
% CLAHE divides the image into tiles and equalizes each tile locally.
% ClipLimit controls contrast enhancement (default 0.01, higher = more contrast)
imgCLAHE = adapthisteq(imgGray, 'ClipLimit', 0.02, 'NumTiles', [8 8]);

%% --- Compute histograms of enhanced images ---
[countsHE,   ~] = imhist(imgHE,    256);
[countsCLAHE,~] = imhist(imgCLAHE, 256);

%% --- Display Results ---
figure('Name','Task 4 – Histogram Processing','NumberTitle','off','Color','w',...
       'Position',[50 50 1200 700]);

% Row 1: Images
subplot(2,4,1); imshow(imgGray);  title('Original Grayscale');
subplot(2,4,2); imshow(imgHE);    title('Histogram Equalized');
subplot(2,4,3); imshow(imgCLAHE); title('CLAHE');
subplot(2,4,4); imshow(img);      title('Original RGB (Reference)');

% Row 2: Histograms
subplot(2,4,5);
bar(binLocations, counts, 'FaceColor',[0.2 0.4 0.8],'EdgeColor','none');
xlabel('Intensity'); ylabel('Count'); title('Histogram – Original');
xlim([0 255]); grid on;

subplot(2,4,6);
bar(binLocations, countsHE, 'FaceColor',[0.2 0.7 0.3],'EdgeColor','none');
xlabel('Intensity'); ylabel('Count'); title('Histogram – After HE');
xlim([0 255]); grid on;

subplot(2,4,7);
bar(binLocations, countsCLAHE, 'FaceColor',[0.9 0.4 0.2],'EdgeColor','none');
xlabel('Intensity'); ylabel('Count'); title('Histogram – After CLAHE');
xlim([0 255]); grid on;

subplot(2,4,8); axis off;
compData = {
    'Method',       'Mean',  'Std',   'Contrast';
    'Original',     sprintf('%.1f',mean(double(imgGray(:)))),   sprintf('%.1f',std(double(imgGray(:)))),   'Low';
    'Hist. Equal.', sprintf('%.1f',mean(double(imgHE(:)))),     sprintf('%.1f',std(double(imgHE(:)))),     'High';
    'CLAHE',        sprintf('%.1f',mean(double(imgCLAHE(:)))),  sprintf('%.1f',std(double(imgCLAHE(:)))),  'Adaptive';
};
columnPos = [0, 0.28, 0.52, 0.75];
rowPos = [0.9, 0.72, 0.52, 0.32];
colors = {'k','k','k','k'};
for r = 1:4
    for c = 1:4
        fontW = 'normal'; if r==1, fontW='bold'; end
        text(columnPos(c), rowPos(r), compData{r,c}, 'FontSize',8,...
             'FontWeight',fontW,'Units','normalized');
    end
end
title('Comparison Table');

sgtitle('Task 4 – Histogram Processing for Human Detection',...
        'FontSize',13,'FontWeight','bold');

%% --- Save Output ---
outputDir = 'outputs';
if ~exist(outputDir,'dir'), mkdir(outputDir); end
saveas(gcf, fullfile(outputDir,'Task4_HistogramProcessing.png'));
fprintf('[Saved] outputs/Task4_HistogramProcessing.png\n');

%% --- Comparative Analysis ---
fprintf('\n--- COMPARATIVE ANALYSIS ---\n');
fprintf('%-20s %-10s %-10s %-12s\n','Method','Mean','Std Dev','Contrast');
fprintf('%-20s %-10.2f %-10.2f %-12s\n','Original',         mean(double(imgGray(:))),   std(double(imgGray(:))),   'Low');
fprintf('%-20s %-10.2f %-10.2f %-12s\n','Hist. Equalized',  mean(double(imgHE(:))),     std(double(imgHE(:))),     'High (global)');
fprintf('%-20s %-10.2f %-10.2f %-12s\n','CLAHE',            mean(double(imgCLAHE(:))),  std(double(imgCLAHE(:))),  'Adaptive (local)');

fprintf('\nKey Insight: CLAHE is preferred for human detection because it enhances\n');
fprintf('local contrast near skin/clothing boundaries without over-amplifying noise.\n');

%% --- Helper ---
function img = createSyntheticHuman()
    img = zeros(300,200,3,'uint8'); img(:,:,:) = 50;
    img(100:220,70:130,1)=220; img(100:220,70:130,2)=160; img(100:220,70:130,3)=120;
    img(50:100,75:125,1)=220;  img(50:100,75:125,2)=160;  img(50:100,75:125,3)=120;
    img(110:190,40:72,1)=210;  img(110:190,40:72,2)=155;  img(110:190,40:72,3)=115;
    img(110:190,128:160,1)=210;img(110:190,128:160,2)=155;img(110:190,128:160,3)=115;
    img(218:280,72:97,1)=180;  img(218:280,72:97,2)=120;  img(218:280,72:97,3)=90;
    img(218:280,103:128,1)=180;img(218:280,103:128,2)=120;img(218:280,103:128,3)=90;
end
