clc; clear; close all;

%% 1. CHARGEMENT DE LA BASE DE DONNÉES (p1.png à p4.png : Sachets en plastique)
fichiersBase = {'p1.png', 'p2.png', 'p3.png', 'p4.png'};
tailleNorm   = [64, 64];
nbBase       = length(fichiersBase);

baseMasques  = cell(1, nbBase);
baseHu       = zeros(nbBase, 4);

for i = 1:nbBase
    I = imread(fichiersBase{i});
    if size(I, 3) == 3
        I = rgb2gray(I);
    end
    bw = I > 128;
    bw = imfill(bw, 'holes');
    bw = garderObjetPrincipal(bw);
    
    baseMasques{i} = normaliserMasque(bw, tailleNorm);
    baseHu(i, :)   = extraireMomentsHu(bw);
end

%% 2. LISTE DES 12 IMAGES À CLASSIFIER (sans 11_2)
nomsBaseTest = {'11', '12', '13', '14', '15', '16', ...
                '21', '22', '23', '24', '25', '26'};

% Seuil de décision (ajustable selon les scores affichés dans la console)
seuilDecision = 0.55;

%% 3. RECONNAISSANCE ET AFFICHAGE DES RÉSULTATS
fprintf('%-10s | %-7s | %-6s | %-7s | %-7s | %-8s | %-6s | %-18s\n', ...
    'Fichier', 'Proche', 'IoU', 'SimHu', 'PenCoul', 'PenCloch', 'Score', 'Résultat');
fprintf('%s\n', repmat('-', 1, 89));

figure('Name', 'Reconnaissance Méduse vs Sachet en plastique', 'Color', 'w');

for k = 1:length(nomsBaseTest)
    % Recherche automatique en .png puis en .jpg
    nomPng = [nomsBaseTest{k}, '.png'];
    nomJpg = [nomsBaseTest{k}, '.jpg'];
    
    if exist(nomPng, 'file') == 2
        nom = nomPng;
    elseif exist(nomJpg, 'file') == 2
        nom = nomJpg;
    else
        fprintf('%-10s | Fichier introuvable (.png / .jpg)\n', nomsBaseTest{k});
        continue;
    end
    
    img = imread(nom);
    
    % Redimensionnement interne pour un traitement rapide et uniforme
    imgProc = img;
    [oh, ow, ~] = size(imgProc);
    if max(oh, ow) > 360
        imgProc = imresize(imgProc, 360 / max(oh, ow));
    end
    
    % Étape A : Segmentation sous-marine (modèle de fond 2D + asymétrie lumineuse)
    bwTest = segmenterSousMarin(imgProc);
    huTest = extraireMomentsHu(bwTest);
    
    % Étape B : Comparaison de forme avec la base (p1.png à p4.png)
    % Précalcul des rotations/miroirs une seule fois par image
    bwSmall = normaliserMasque(bwTest, tailleNorm);
    masquesRot = precalculerRotations(bwSmall, tailleNorm);
    
    meilleurIoU = 0;
    meilleureSimHu = 0;
    meilleurScoreForme = -Inf;
    idxProche = 1;
    
    for i = 1:nbBase
        iou = calculerMaxIoU(masquesRot, baseMasques{i});
        distHu = norm(huTest - baseHu(i, :));
        simHu = exp(-0.8 * distHu);
        
        scoreForme = 0.70 * iou + 0.30 * simHu;
        if scoreForme > meilleurScoreForme
            meilleurScoreForme = scoreForme;
            meilleurIoU = iou;
            meilleureSimHu = simHu;
            idxProche = i;
        end
    end
    
    % Étape C : Pénalité chromatique (teintes rosées/violettes/chaudes des méduses)
    penaliteCouleur = calculerIndiceMeduseCouleur(imgProc, bwTest);
    
    % Étape D : Pénalité morphologique de cloche (dôme convexe et circulaire des méduses)
    penaliteCloche = calculerIndiceClocheMeduse(bwTest);
    
    % Score final de ressemblance avec un sachet en plastique
    scoreFinal = max(0, meilleurScoreForme - penaliteCouleur - penaliteCloche);
    
    % Décision
    if scoreFinal >= seuilDecision
        resultat = 'Sachet en plastique';
        couleurTitre = [0.85, 0.20, 0.10]; % Rouge
    else
        resultat = 'Méduse';
        couleurTitre = [0.10, 0.45, 0.85]; % Bleu
    end
    
    fprintf('%-10s | %-7s | %-6.3f | %-7.3f | %-7.3f | %-8.3f | %-6.3f | %-18s\n', ...
        nom, fichiersBase{idxProche}, meilleurIoU, meilleureSimHu, ...
        penaliteCouleur, penaliteCloche, scoreFinal, resultat);
    
    % Affichage graphique (grille 3x4 pour les 12 images)
    subplot(3, 4, k);
    imshow(img);
    title(sprintf('%s\n%s (%.2f)', nom, resultat, scoreFinal), ...
        'Color', couleurTitre, 'FontSize', 8, 'Interpreter', 'none');
end

%% ========================================================================
%  FONCTIONS LOCALES
%  ========================================================================

function bw = segmenterSousMarin(img)
    if size(img, 3) ~= 3
        bw = imbinarize(img);
        bw = garderObjetPrincipal(imfill(bw, 'holes'));
        return;
    end
    
    lab = rgb2lab(img);
    L = lab(:, :, 1);
    a = lab(:, :, 2);
    b = lab(:, :, 3);
    [h, w] = size(L);
    
    % Estimation d'un plan 2D de la couleur de l'eau sur les bords (gère les gradients lumineux)
    marge = max(4, round(0.06 * min(h, w)));
    masqueBord = false(h, w);
    masqueBord(round(h*0.12):end, 1:marge) = true;
    masqueBord(round(h*0.12):end, w-marge+1:end) = true;
    masqueBord(h-marge+1:end, :) = true;
    
    [Ygrid, Xgrid] = ndgrid(1:h, 1:w);
    xB = Xgrid(masqueBord) / w;
    yB = Ygrid(masqueBord) / h;
    LB = L(masqueBord);
    aB = a(masqueBord);
    bB = b(masqueBord);
    
    % Rejet robuste des pixels aberrants (reflets, coraux ou objet touchant le bord)
    medL = median(LB); madL = max(3, 1.4826 * median(abs(LB - medL)));
    medA = median(aB); madA = max(2, 1.4826 * median(abs(aB - medA)));
    medB = median(bB); madB = max(2, 1.4826 * median(abs(bB - medB)));
    inliers = abs(LB - medL) <= 2.0 * madL & ...
              abs(aB - medA) <= 2.5 * madA & ...
              abs(bB - medB) <= 2.5 * madB;
    if nnz(inliers) < 40
        inliers = true(size(yB));
    end
    
    M = [ones(nnz(inliers), 1), xB(inliers), yB(inliers)];
    cL = M \ LB(inliers);
    cA = M \ aB(inliers);
    cB = M \ bB(inliers);
    
    Xn = Xgrid / w;
    Yn = Ygrid / h;
    Lbg = cL(1) + cL(2) * Xn + cL(3) * Yn;
    Abg = cA(1) + cA(2) * Xn + cA(3) * Yn;
    Bbg = cB(1) + cB(2) * Xn + cB(3) * Yn;
    
    % Distance asymétrique par rapport à l'eau : ignore le fond sombre (rochers/coraux)
    dLpos = max(0, L - Lbg);
    dChroma = sqrt(1.2 * (a - Abg).^2 + 0.8 * (b - Bbg).^2);
    fondSombre = (L < Lbg - 6) & (a < 4);
    
    distEau = sqrt(dLpos.^2 + dChroma.^2);
    distEau(fondSombre) = 0;
    distEau = medfilt2(mat2gray(distEau), [5 5]);
    
    % Seuillage d'Otsu légèrement assoupli pour conserver les zones translucides
    th = graythresh(distEau);
    bw = distEau > (0.85 * th);
    bw = imopen(bw, strel('disk', 3));
    bw = imclose(bw, strel('disk', 7));
    bw = imfill(bw, 'holes');
    bw = bwareaopen(bw, round(0.005 * h * w));
    
    bw = garderObjetPrincipal(bw);
end

function bwOut = garderObjetPrincipal(bw)
    [L, num] = bwlabel(bw);
    if num == 0
        bwOut = bw;
        return;
    end
    
    [h, w] = size(bw);
    centreImg = [w/2, h/2];
    diagImg = hypot(w, h);
    
    stats = regionprops(L, 'Area', 'Centroid', 'BoundingBox');
    meilleurPoids = -Inf;
    idxMeilleur = 1;
    
    for i = 1:num
        aire = stats(i).Area;
        distCentre = norm(stats(i).Centroid - centreImg) / diagImg;
        bb = stats(i).BoundingBox;
        
        estRefletHaut = (bb(2) <= 2) && (bb(4) < 0.25 * h);
        poids = aire / (0.3 + distCentre);
        if estRefletHaut
            poids = poids * 0.1;
        end
        
        if poids > meilleurPoids
            meilleurPoids = poids;
            idxMeilleur = i;
        end
    end
    
    bwOut = (L == idxMeilleur);
end

function bwNorm = normaliserMasque(bw, taille)
    if ~any(bw(:))
        bwNorm = false(taille);
        return;
    end
    stats = regionprops(bw, 'BoundingBox');
    bwCrop = imcrop(bw, stats(1).BoundingBox);
    
    % Préservation du ratio d'aspect par remplissage carré avant redimensionnement
    [rh, rw] = size(bwCrop);
    cote = max(rh, rw);
    carre = false(cote, cote);
    offY = floor((cote - rh) / 2);
    offX = floor((cote - rw) / 2);
    carre(offY+1:offY+rh, offX+1:offX+rw) = bwCrop;
    
    bwNorm = imresize(carre, taille, 'nearest');
end

function masquesRot = precalculerRotations(bwSmall, taille)
    angles = 0:15:345;
    masquesRot = false(taille(1), taille(2), 2 * length(angles));
    versions = {bwSmall, fliplr(bwSmall)};
    idx = 0;
    for v = 1:2
        for angle = angles
            idx = idx + 1;
            bwRot = imrotate(versions{v}, angle, 'nearest', 'loose');
            masquesRot(:, :, idx) = normaliserMasque(bwRot, taille);
        end
    end
end

function maxIoU = calculerMaxIoU(masquesRot, bwRefNorm)
    maxIoU = 0;
    if ~any(bwRefNorm(:))
        return;
    end
    nbRot = size(masquesRot, 3);
    for i = 1:nbRot
        m = masquesRot(:, :, i);
        inter = nnz(m & bwRefNorm);
        uni   = nnz(m | bwRefNorm);
        iou   = inter / (uni + eps);
        if iou > maxIoU
            maxIoU = iou;
        end
    end
end

function huLog = extraireMomentsHu(bw)
    if ~any(bw(:))
        huLog = zeros(1, 4);
        return;
    end
    
    img = double(bw);
    [h, w] = size(img);
    [X, Y] = meshgrid(1:w, 1:h);
    
    m00 = sum(img(:)) + eps;
    xBar = sum(sum(X .* img)) / m00;
    yBar = sum(sum(Y .* img)) / m00;
    
    dx = X - xBar;
    dy = Y - yBar;
    
    eta20 = sum(sum((dx.^2) .* img)) / (m00^2);
    eta02 = sum(sum((dy.^2) .* img)) / (m00^2);
    eta11 = sum(sum((dx .* dy) .* img)) / (m00^2);
    eta30 = sum(sum((dx.^3) .* img)) / (m00^2.5);
    eta03 = sum(sum((dy.^3) .* img)) / (m00^2.5);
    eta21 = sum(sum((dx.^2 .* dy) .* img)) / (m00^2.5);
    eta12 = sum(sum((dx .* dy.^2) .* img)) / (m00^2.5);
    
    hu1 = eta20 + eta02;
    hu2 = (eta20 - eta02)^2 + 4 * (eta11^2);
    hu3 = (eta30 - 3*eta12)^2 + (3*eta21 - eta03)^2;
    hu4 = (eta30 + eta12)^2 + (eta21 + eta03)^2;
    
    hu = [hu1, hu2, hu3, hu4];
    huLog = (-sign(hu) .* log10(abs(hu) + eps)) / 10;
end

function penalite = calculerIndiceMeduseCouleur(img, bw)
    if size(img, 3) ~= 3 || ~any(bw(:))
        penalite = 0;
        return;
    end
    
    lab = rgb2lab(img);
    aObjet = lab(:, :, 2);
    aObjet = aObjet(bw);
    
    hsv = rgb2hsv(img);
    H = hsv(:, :, 1); S = hsv(:, :, 2); V = hsv(:, :, 3);
    HObj = H(bw); SObj = S(bw); VObj = V(bw);
    
    % Détection des pigments biologiques (rose, magenta, violet, rougeâtre, ambré)
    masquePigment = (aObjet > 5) | ...
        (((HObj >= 0.65 & HObj <= 0.98) | (HObj <= 0.10)) & SObj > 0.25 & VObj > 0.10);
    ratioPigment = mean(masquePigment);
    
    penalite = min(0.50, 2.2 * max(0, ratioPigment - 0.025));
end

function penalite = calculerIndiceClocheMeduse(bw)
    if ~any(bw(:))
        penalite = 0;
        return;
    end
    
    stats = regionprops(bw, 'Solidity', 'Area', 'Perimeter');
    if isempty(stats)
        penalite = 0;
        return;
    end
    
    solidite = stats(1).Solidity;
    circularite = 4 * pi * stats(1).Area / (stats(1).Perimeter^2 + eps);
    
    % Les méduses présentent une ombrelle lisse, convexe et circulaire,
    % contrairement aux sachets plastiques pliés ou munis d'anses (concaves)
    penSolid = max(0, (solidite - 0.80) / 0.15);
    penCirc  = max(0, (circularite - 0.45) / 0.30);
    
    penalite = min(0.50, 0.28 * penSolid + 0.25 * penCirc);
end