function T = ann_combos(algos, datasets)
%ann_combos  Combinaciones algoritmo x dataset habilitadas (las 47 de algorithms.sh: 8 algoritmos x ds1-4,7,8; DKCA sin ds4).
%   T es una celda Nx2 {algoritmo, dataset}. Opcional: filtrar por lista de algoritmos y de datasets.
    enabled = struct('MOEACKF',[1 2 3 4 7 8],'SNSGAII',[1 2 3 4 7 8],'TSSPARSEEA',[1 2 3 4 7 8], ...
                     'PMMOEA',[1 2 3 4 7 8],'DKCA',[1 2 3 7 8],'SECSO',[1 2 3 4 7 8], ...
                     'SPARSEEA2',[1 2 3 4 7 8],'SLMEA',[1 2 3 4 7 8]);
    names = fieldnames(enabled)';
    if nargin < 1 || isempty(algos),    algos = names;      end
    if nargin < 2 || isempty(datasets), datasets = [1 2 3 4 7 8]; end
    if ischar(algos), algos = {algos}; end
    T = {};
    for i = 1 : numel(algos)
        a = upper(algos{i});
        if ~isfield(enabled,a), error('ann_combos:algo','Algoritmo desconocido: %s',a); end
        for d = datasets(:)'
            if any(enabled.(a) == d), T(end+1,:) = {a,d}; end %#ok<AGROW>
        end
    end
end
