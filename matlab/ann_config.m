function C = ann_config()
%ann_config  Presupuestos y constantes de la linea base ANN en MATLAB (los mismos que matlab_ann.py y la SNN en C++).
%   Si se cambia algo aqui, cambiarlo tambien en matlab_ann.py (SEARCH_MAXFE, FINAL_MAXFE, ...) si se usa ese camino.
    C.datasets      = [1 2 3 4 7 8];
    C.searchMaxFE   = containers.Map(num2cell([1 2 3 4 7 8]), num2cell([9900 11500 13900 28300 10000 30000]));
    C.finalMaxFE    = containers.Map(num2cell([1 2 3 4 7 8]), num2cell([20000 20000 40000 40000 10000 30000]));
    C.searchNH      = [20 40 80];     % la busqueda promedia el HV de estas redes ocultas...
    C.searchNH8     = [20 40];        % ...salvo en ds8 (libras: 90 clases de entrada, D enorme)
    C.finalNH       = 40;             % las 31 corridas finales usan 40 ocultas
    C.popsize       = 100;            % N cuando no se busca
    C.trials        = 60;             % trials por estudio
    C.nStartup      = 10;             % trials aleatorios iniciales de la busqueda (como el TPE de Optuna)
    C.runs          = 31;
    C.seed0         = 50;             % semillas 50..80
end
