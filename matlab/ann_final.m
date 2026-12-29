function ann_final(algo, ds, nHidden, N, maxFE, seed0, nRuns, paramsFile, outDir, useGPU)
%ann_final  Las corridas finales (semillas seed0..seed0+nRuns-1) de un algoritmo en un dataset.
%
%   Por corrida escribe en outDir: <algo>_ds<ds>_nh<nh>_run<k>.json (hv, tiempo, FE, mejor red) y
%   <algo>_ds<ds>_nh<nh>_run<k>_front.csv (f1_complexity, f2_train_error). Se reanuda solo: salta las
%   corridas cuyo .json ya existe. Al final deja ds<ds>_<algo>_matlab.csv con el formato de MATLAB_RESULTS
%   (accuracy, complexity, hv) mas seed, time_s, evals, popsize y maxfe.
    params = struct();
    if ~isempty(paramsFile)
        params = jsondecode(fileread(paramsFile));
    end
    if nargin < 10, useGPU = 0; end
    if ~exist(outDir,'dir'), mkdir(outDir); end
    label = lower(algo);
    stem  = sprintf('%s_ds%d_nh%d',label,ds,nHidden);
    for k = 1 : nRuns
        jf = fullfile(outDir,sprintf('%s_run%d.json',stem,k));
        if exist(jf,'file'), continue; end
        seed = seed0 + k - 1;
        try
            R = ann_one(algo, ds, nHidden, N, maxFE, seed, params, useGPU);
        catch err
            % El algoritmo original se cayo (p. ej. DKCA sin dimensiones tras la reduccion). Se anota y la corrida
            % NO entra en la tabla agregada; el .json con failed=true la marca como hecha (misma semilla = mismo fallo).
            msg = strrep(err.message, sprintf('\n'), ' ');
            fprintf('run %d/%d seed=%d FALLO: %s\n',k,nRuns,seed,msg);
            fid = fopen(jf,'w'); fprintf(fid,'%s',jsonencode(struct('run',k,'seed',seed,'failed',true,'error',msg))); fclose(fid);
            continue;
        end
        [~,i] = min(R.objs(:,2) + 1e-9*R.objs(:,1));   % mejor error; desempate por menor complejidad
        S = struct('run',k,'seed',seed,'hv',R.hv,'time_s',R.time,'evals',R.fe, ...
                   'accuracy',1-R.objs(i,2),'complexity',R.objs(i,1),'front_size',size(R.objs,1));
        ff = fopen(fullfile(outDir,sprintf('%s_run%d_front.csv',stem,k)),'w');
        fprintf(ff,'f1_complexity,f2_train_error\n');
        fprintf(ff,'%.10g,%.10g\n',R.objs');
        fclose(ff);
        fid = fopen(jf,'w'); fprintf(fid,'%s',jsonencode(S)); fclose(fid);   % el .json se escribe al final: marca la corrida como hecha
        fprintf('run %d/%d seed=%d HV=%.6f (%.1fs)\n',k,nRuns,seed,R.hv,R.time);
    end
    % Tabla agregada
    out = fullfile(outDir,sprintf('ds%d_%s_matlab.csv',ds,label));
    fid = fopen(out,'w');
    fprintf(fid,'accuracy,complexity,hv,seed,time_s,evals,popsize,maxfe,nhidden\n');
    nFail = 0;
    for k = 1 : nRuns
        jf = fullfile(outDir,sprintf('%s_run%d.json',stem,k));
        if ~exist(jf,'file'), continue; end
        S = jsondecode(fileread(jf));
        if isfield(S,'failed') && S.failed, nFail = nFail + 1; continue; end
        fprintf(fid,'%.10g,%.10g,%.10g,%d,%.4f,%d,%d,%d,%d\n',S.accuracy,S.complexity,S.hv,S.seed,S.time_s,S.evals,N,maxFE,nHidden);
    end
    fclose(fid);
    if nFail > 0, fprintf('ATENCION: %d de %d corridas fallaron (no entran en %s)\n',nFail,nRuns,out); end
end
