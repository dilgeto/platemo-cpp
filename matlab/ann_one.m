function R = ann_one(algo, ds, nHidden, N, maxFE, seed, params, useGPU)
%ann_one  Una ejecucion de un algoritmo ORIGINAL de PlatEMO sobre Sparse_NN (ANN esparcida).
%
%   R = ann_one(algo, ds, nHidden, N, maxFE, seed, params, useGPU)
%
%   algo    SNSGAII | MOEACKF | PMMOEA | SECSO | SLMEA | TSSPARSEEA | DKCA | SPARSEEA2
%   ds      1-4 -> Sparse_NN original (Dataset_NN.mat); 7, 8 -> Sparse_NN_CSV (data/Dataset_NN_<ds>.csv)
%   params  struct con los parametros NATIVOS del algoritmo (los que su ParameterSet acepta); lo que falte
%           toma el valor por defecto del original. Campos: sLower, sUpper (SNSGAII); LMax, LMin (SECSO);
%           r_eva, nGroup (TSSPARSEEA); t, k (DKCA). MOEACKF, PMMOEA y SPARSEEA2 no tienen ninguno.
%   useGPU  solo SLMEA tiene rama GPU (su parametro useGPU); el resto del codigo original no usa GPU.
%
%   No se modifica ningun archivo de PlatEMO. El HV es la metrica HV de PlatEMO con Problem.optimum, igual
%   que HV.hpp del C++ (objetivos normalizados a [0,1.1], punto de referencia 1).
%   R: hv, objs (frente no dominado: [complejidad, error de entrenamiento]), time, fe, D.

    ann_paths();
    if nargin < 7 || isempty(params), params = struct(); end
    if nargin < 8, useGPU = 0; end

    algo = upper(algo);
    switch algo
        case 'SNSGAII'      % ParameterSet({@vssps,0.75,1}, @spm, @ssbx): solo se tocan los limites de vssps
            ALG = @SNSGAII;
            par = {{@vssps, getp(params,'sLower',0.75), getp(params,'sUpper',1)}};
        case 'SECSO'        % ParameterSet(0.35, 0)
            ALG = @SECSO;
            par = {getp(params,'LMax',0.35), getp(params,'LMin',0)};
        case 'TSSPARSEEA'   % ParameterSet(0.1, 50)
            ALG = @TSSparseEA;
            par = {getp(params,'r_eva',0.1), round(getp(params,'nGroup',50))};
        case 'DKCA'         % ParameterSet(0.3, 4)
            ALG = @DKCA;
            par = {getp(params,'t',0.3), round(getp(params,'k',4))};
        case 'SLMEA'        % ParameterSet(0): useGPU
            ALG = @SLMEA;
            par = {double(useGPU)};
            if useGPU && gpuDeviceCount == 0
                error('ann_one:gpu','Se pidio GPU para SLMEA pero MATLAB no ve ninguna');
            end
        case 'MOEACKF'
            ALG = @MOEACKF;  par = {};
        case 'PMMOEA'
            ALG = @PMMOEA;   par = {};
        case 'SPARSEEA2'
            ALG = @SparseEA2; par = {};
        otherwise
            error('ann_one:algo','Algoritmo desconocido: %s',algo);
    end

    if ds <= 4, PRO = @Sparse_NN; else, PRO = @Sparse_NN_CSV; end

    rng(seed);
    Problem   = PRO('N',N,'maxFE',maxFE,'parameter',{ds,nHidden});
    % 'save',0 deja solo la poblacion final; outputFcn vacio evita el clc/figuras del DefaultOutput.
    Algorithm = ALG('parameter',par,'save',0,'outputFcn',@(varargin) []);
    t0 = tic;
    Algorithm.Solve(Problem);
    R.time = toc(t0);
    P      = Algorithm.result{end};
    R.hv   = HV(P,Problem.optimum);
    B      = P.best;
    R.objs = B.objs;
    R.fe   = Problem.FE;
    R.D    = Problem.D;
end

function v = getp(params, name, default)
    if isfield(params,name) && ~isempty(params.(name))
        v = params.(name);
    else
        v = default;
    end
end
