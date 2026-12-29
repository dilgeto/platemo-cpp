function root = ann_paths()
%ann_paths  Agrega PlatEMO y este directorio al path de MATLAB, una sola vez por proceso.
%   PlatEMO se busca en $PLATEMO_DIR o en los candidatos de abajo. Se hace lo mismo que
%   platemo(): addpath(genpath(raiz)); ALGORITHM.Solve pone despues al frente la carpeta del algoritmo, que
%   es lo que resuelve los Operator.m / EnvironmentalSelection.m homonimos de cada algoritmo.
    persistent done
    here = fileparts(mfilename('fullpath'));
    root = getenv('PLATEMO_DIR');
    if isempty(root)
        % Candidatos: paquete portable (<raiz>/PlatEMO/platemo.m), PlatEMO/PlatEMO junto a la raiz, y la
        % disposicion del repo (../../PlatEMO/PlatEMO respecto de platemo-cpp/matlab).
        cand = {fullfile(here,'..','PlatEMO'), fullfile(here,'..','PlatEMO','PlatEMO'), fullfile(here,'..','..','PlatEMO','PlatEMO')};
        root = cand{end};
        for i = 1 : numel(cand)
            if exist(fullfile(cand{i},'platemo.m'),'file'), root = cand{i}; break; end
        end
    end
    if isempty(done)
        if ~exist(fullfile(root,'platemo.m'),'file')
            error('ann_paths:platemo','No se encuentra PlatEMO en %s (defina PLATEMO_DIR)',root);
        end
        if verLessThan('matlab','9.4')
            error('ann_paths:version','PlatEMO necesita MATLAB R2018a o superior; este script usa ademas -batch (R2019a)');
        end
        addpath(genpath(root));
        addpath(here);
        done = true;
    end
end
