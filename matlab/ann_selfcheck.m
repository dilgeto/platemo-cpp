function ann_selfcheck(useGPU)
%ann_selfcheck  Prueba corta en MATLAB real, ANTES de lanzar la busqueda o las finales.
%
%   matlab -batch "addpath('matlab'); ann_selfcheck"        % o ann_selfcheck(1) para SLMEA con GPU
%
%   1. Que Sparse_NN_CSV (copia para ds7/ds8) evalua igual que el Sparse_NN original en ds1.
%   2. Que los 8 algoritmos originales corren sobre ds1 (original) y ds7 (CSV) y devuelven un HV finito.
%   3. Que los parametros nativos (S-NSGA-II, S-ECSO, TS-SparseEA, DKCA) los acepta ParameterSet.
%   Termina con error si algo falla, para que `matlab -batch` salga con codigo distinto de cero.
    if nargin < 1, useGPU = 0; end
    ann_paths();
    fprintf('MATLAB %s | PlatEMO: %s\n', version, ann_paths());
    nfail = 0;

    % 1. Sparse_NN_CSV frente al original (mismos pesos, mismo fine-tuning)
    rng(1);
    P1 = Sparse_NN('N',20,'maxFE',100,'parameter',{1,5});
    P2 = Sparse_NN_CSV('N',20,'maxFE',100,'parameter',{1,5});
    dec = (rand(20,P1.D)-0.5)*2 .* randi([0 1],20,P1.D);
    o1  = P1.Evaluation(dec).objs;
    o2  = P2.Evaluation(dec).objs;
    d   = max(abs(o1(:)-o2(:)));
    fprintf('Sparse_NN_CSV vs Sparse_NN (ds1): D=%d/%d, diferencia maxima de objetivos = %.4g\n',P1.D,P2.D,d);
    if P1.D ~= P2.D || d > 0.05
        fprintf('  FALLO: no coinciden (se esperaba <= 0.05; el CSV redondea los datos)\n'); nfail = nfail + 1;
    end

    % 2. Los 8 algoritmos, parametros por defecto
    algos = {'SNSGAII','MOEACKF','PMMOEA','SECSO','SLMEA','TSSPARSEEA','DKCA','SPARSEEA2'};
    fprintf('%-11s %-4s %-9s %-8s %-8s %s\n','algoritmo','ds','HV','FE','frente','s');
    for ds = [1 7]
        for i = 1 : numel(algos)
            nfail = nfail + check(algos{i}, ds, struct(), useGPU && strcmp(algos{i},'SLMEA'));
        end
    end

    % 3. Parametros nativos
    nat = {'SNSGAII', struct('sLower',0.6,'sUpper',0.8); ...
           'SECSO',   struct('LMax',0.5,'LMin',0.1); ...
           'TSSPARSEEA', struct('r_eva',0.2,'nGroup',20); ...
           'DKCA',    struct('t',0.5,'k',3)};
    for i = 1 : size(nat,1)
        nfail = nfail + check(nat{i,1}, 1, nat{i,2}, 0);
    end

    % 3b. El orquestador solo-MATLAB (ann_search: TPE, CSV del estudio, reanudacion) con 2 trials minusculos
    try
        tmp = tempname; mkdir(tmp);
        b1 = ann_search('DKCA',1,tmp,'trials',2,'maxfe',1500,'nhidden',5,'verbose',false);
        b2 = ann_search('DKCA',1,tmp,'trials',3,'maxfe',1500,'nhidden',5,'verbose',false);   % reanuda: solo corre el trial 3
        if b1.n ~= 2 || b2.n ~= 3, error('conteo de trials incorrecto (%d, %d; se esperaba 2 y 3)',b1.n,b2.n); end
        fprintf('ann_search OK (3 trials, reanudacion incluida)\n');
        rmdir(tmp,'s');
    catch err
        fprintf('ann_search ERROR: %s\n',err.message); nfail = nfail + 1;
    end

    % 4. GPU (solo SLMEA tiene rama GPU): modelo, memoria y si de verdad acelera.
    %    OJO: con useGPU el Sparse_NN original evalua con gpuArray (SLMEA.m pasa OffDec.*OffMask a
    %    Problem.Evaluation) y su Train recorre las muestras una a una: puede ser MAS LENTO que la CPU.
    if useGPU
        try
            g = gpuDevice;
            fprintf('GPU: %s | capacidad %s | memoria %.1f GB (libre %.1f GB)\n',g.Name,g.ComputeCapability, ...
                    g.TotalMemory/2^30,g.AvailableMemory/2^30);
            for ds = [1 7]
                tc = ann_one('SLMEA',ds,20,100,3000,1,struct(),0).time;
                tg = ann_one('SLMEA',ds,20,100,3000,1,struct(),1).time;
                fprintf('SLMEA ds%d (20 ocultas, 3000 FE): CPU %.1f s | GPU %.1f s | GPU/CPU = %.2f\n',ds,tc,tg,tg/tc);
            end
            fprintf('Si GPU/CPU > 1, no uses --gpu en la busqueda ni en las finales.\n');
        catch err
            fprintf('GPU ERROR: %s\n',err.message); nfail = nfail + 1;
        end
    end

    if nfail > 0
        error('ann_selfcheck:fail','%d comprobaciones fallaron',nfail);
    end
    fprintf('TODO OK\n');
end

function bad = check(algo, ds, params, gpu)
    bad = 0;
    try
        R = ann_one(algo, ds, 5, 32, 2000, 1, params, gpu);   % N=32: PM-MOEA exige N par y S-ECSO N no multiplo de 3
        ok = isfinite(R.hv) && R.hv >= 0 && R.hv <= 1.5 && size(R.objs,1) >= 1 && size(R.objs,2) == 2;
        fprintf('%-11s %-4d %-9.4f %-8d %-8d %.1f%s\n',algo,ds,R.hv,R.fe,size(R.objs,1),R.time, ...
                ternary(isempty(fieldnames(params)),'',' (params nativos)'));
        if ~ok, fprintf('  FALLO: HV o frente no validos\n'); bad = 1; end
    catch err
        fprintf('%-11s %-4d ERROR: %s\n',algo,ds,err.message); bad = 1;
    end
end

function s = ternary(c,a,b)
    if c, s = a; else, s = b; end
end
