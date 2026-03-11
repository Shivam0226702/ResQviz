%% =========================================================
%  TASK 8: Morphological Operations
%  Project: Human Detection Using Image Processing
%  Vidyalankar Institute of Technology | MVRP Lab Week 8
%  =========================================================
%  Concepts: Erosion, Dilation, Opening, Closing
%            Applied to refine the skin detection mask
% ==========================================================

clc; clear; close all;

%% --- Load Skin Mask (from Task 7) or recompute ---
outputDir = 'outputs';
maskFile  = fullfile(outputDir, 'skinMask.mat');

if isfile(maskFile)
    load(maskFile, 'skinMask', 'img');
    fprintf('[Loaded] Skin mask from Task 7 output.\n');
else
    fprintf('[INFO] Task 7 output not found. Recomputing skin mask...\n');
    imgPath = 'human.jpg';
    if ~isfile(imgPath)
        img = createSyntheticHuman();
    else
        img = imread(imgPath);
    end
    imgHSV   = rgb2hsv(img);
    H = imgHSV(:,:,1); S = imgHSV(:,:,2); V = imgHSV(:,:,3);
    skinMask = (H>=0.0)&(H<=0.10)&(S>=0.15)&(S<=0.90)&(V>=0.20);
end

fprintf('=== Task 8: Morphological Operations ===\n');
fprintf('Input mask size  : %d x %d\n', size(skinMask,1), size(skinMask,2));
fprintf('Raw skin pixels  : %d (%.1f%%)\n\n', sum(skinMask(:)), ...
        100*sum(skinMask(:))/numel(skinMask));

%% =========================================================
%  Structuring Elements (SE)
% ==========================================================

% Disk SE – circular, best for human body shapes (rounded)
seDisk3  = strel('disk', 3);    % Small  – fine noise removal
seDisk7  = strel('disk', 7);    % Medium – fill gaps in body
seDisk12 = strel('disk', 12);   % Large  – aggressive closing

% Square SE – for comparison
seSquare5 = strel('square', 5);

fprintf('Structuring Elements Used:\n');
fprintf('  Disk(r=3)  – fine-grain noise removal\n');
fprintf('  Disk(r=7)  – gap-filling between body parts\n');
fprintf('  Disk(r=12) – aggressive closing for full body region\n');
fprintf('  Square(5)  – comparison with non-isotropic SE\n\n');

%% =========================================================
%  STEP 1: Erosion  (shrinks white regions / removes small noise)
% ==========================================================
maskEroded3 = imerode(skinMask, seDisk3);
maskEroded7 = imerode(skinMask, seDisk7);

%% =========================================================
%  STEP 2: Dilation  (expands white regions / fills small holes)
% ==========================================================
maskDilated3 = imdilate(skinMask, seDisk3);
maskDilated7 = imdilate(skinMask, seDisk7);

%% =========================================================
%  STEP 3: Opening = Erosion then Dilation
%  Effect: Removes small white noise blobs while preserving large regions
% ==========================================================
maskOpened   = imopen(skinMask, seDisk3);

%% =========================================================
%  STEP 4: Closing = Dilation then Erosion
%  Effect: Fills small holes & connects nearby skin regions
% ==========================================================
maskClosed   = imclose(skinMask, seDisk7);

%% =========================================================
%  STEP 5: Combined Pipeline (recommended for human detection)
%  Open (remove noise) → Close (fill gaps) → Fill holes
% ==========================================================
maskPipeline = imopen(skinMask, seDisk3);          % Remove tiny noise
maskPipeline = imclose(maskPipeline, seDisk12);    % Fill body gaps
maskPipeline = imfill(maskPipeline, 'holes');      % Fill enclosed holes
maskPipeline = imerode(maskPipeline, seDisk3);     % Smooth boundary

fprintf('Pipeline applied: Open → Close → Fill holes → Erode\n');
fprintf('  Pixels before pipeline : %d\n', sum(skinMask(:)));
fprintf('  Pixels after pipeline  : %d\n\n', sum(maskPipeline(:)));

%% --- Display: All Operations ---
figure('Name','Task 8 – Morphological Operations','NumberTitle','off','Color','w',...
       'Position',[50 50 1300 700]);

subplot(2,4,1); imshow(skinMask);      title('Raw Skin Mask (Task 7)');
subplot(2,4,2); imshow(maskEroded3);   title('Erosion (disk r=3)');
subplot(2,4,3); imshow(maskEroded7);   title('Erosion (disk r=7)');
subplot(2,4,4); imshow(maskDilated7);  title('Dilation (disk r=7)');
subplot(2,4,5); imshow(maskOpened);    title('Opening (disk r=3)');
subplot(2,4,6); imshow(maskClosed);    title('Closing (disk r=7)');
subplot(2,4,7); imshow(maskPipeline);  title('Combined Pipeline');
subplot(2,4,8); 
    imgOut = img;
    for c = 1:3
        ch = imgOut(:,:,c);
        ch(~maskPipeline) = uint8(double(ch(~maskPipeline))*0.2);
        imgOut(:,:,c) = ch;
    end
    imshow(imgOut); title('Final Skin Region');

sgtitle('Task 8 – Morphological Operations on Skin Mask',...
        'FontSize',12,'FontWeight','bold');

if ~exist(outputDir,'dir'), mkdir(outputDir); end
saveas(gcf, fullfile(outputDir,'Task8_MorphologicalOps.png'));

% Save refined mask for Task 9
save(fullfile(outputDir,'refinedMask.mat'), 'maskPipeline', 'img');
fprintf('[Saved] outputs/Task8_MorphologicalOps.png\n');
fprintf('[Saved] outputs/refinedMask.mat (used by Task 9)\n');

%% --- Display: Structuring Element Visualization ---
figure('Name','Task 8 – Structuring Elements','NumberTitle','off','Color','w',...
       'Position',[50 800 800 300]);
subplot(1,4,1); imshow(seDisk3.Neighborhood);  title('Disk SE r=3');
subplot(1,4,2); imshow(seDisk7.Neighborhood);  title('Disk SE r=7');
subplot(1,4,3); imshow(seDisk12.Neighborhood); title('Disk SE r=12');
subplot(1,4,4); imshow(seSquare5.Neighborhood);title('Square SE 5x5');
sgtitle('Structuring Element Shapes','FontSize',11);

saveas(gcf, fullfile(outputDir,'Task8_StructuringElements.png'));

%% --- Structural Element Explanation ---
fprintf('\n--- STRUCTURAL ELEMENT EXPLANATION ---\n');
fprintf('Erosion  : Removes pixels at object boundary. Eliminates noise smaller than SE.\n');
fprintf('Dilation : Adds pixels to boundary. Connects nearby disconnected skin regions.\n');
fprintf('Opening  : Erosion followed by dilation. Smooths contour & removes small spots.\n');
fprintf('Closing  : Dilation followed by erosion. Fills narrow gaps, small holes in body.\n\n');
fprintf('Disk SE is preferred for human body (rounded shapes).\n');
fprintf('Larger SE produces more aggressive effects but may merge unrelated regions.\n');

%% --- Helper ---
function img = createSyntheticHuman()
    img = zeros(300,200,3,'uint8'); img(:,:,:)=50;
    img(100:220,70:130,1)=220; img(100:220,70:130,2)=160; img(100:220,70:130,3)=120;
    img(50:100,75:125,1)=220;  img(50:100,75:125,2)=160;  img(50:100,75:125,3)=120;
    img(110:190,40:72,1)=210;  img(110:190,40:72,2)=155;  img(110:190,40:72,3)=115;
    img(110:190,128:160,1)=210;img(110:190,128:160,2)=155;img(110:190,128:160,3)=115;
    img(218:280,72:97,1)=180;  img(218:280,72:97,2)=120;  img(218:280,72:97,3)=90;
    img(218:280,103:128,1)=180;img(218:280,103:128,2)=120;img(218:280,103:128,3)=90;
end
