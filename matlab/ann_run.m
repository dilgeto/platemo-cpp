function ann_run(algo, ds, varargin)
%ann_run  Una combinacion algoritmo x dataset de principio a fin, solo en MATLAB: busqueda de hiperparametros
%         y 31 corridas finales con la mejor configuracion.
%
%   ann_run('SLMEA', 4)
%   ann_run('DKCA', 1, 'stage','search')            % solo la busqueda   ('final' = solo las corridas; 'all' = ambas)
%   ann_run('SECSO', 7, 'trials',60, 'runs',31, 'searchDir','bo', 'finalDir','res')
%
%   Opciones (nombre,valor): stage ('all'), trials (60), runs (31), seed (50: semillas 50-80), tuneN (true),
%   maxfe ([]: reemplaza AMBOS maxFE, para pruebas cortas), nhidden ([]: redes de la busqueda), gpu (0),
%   workers (0), searchDir, finalDir. Por defecto las carpetas son <raiz>/bo_results/cluster_matlab y
%   <raiz>/results_matlab, con <raiz> = $ANN_OUT_DIR o, si no existe, la carpeta superior a esta.
%   Es reanudable: repetir la misma llamada continua la busqueda y salta las corridas ya hechas.
    C  = ann_config();
    out = getenv('ANN_OUT_DIR');
    if isempty(out), out = fullfile(fileparts(mfilename('fullpath')),'..'); end
    sdef = fullfile(out,'bo_results','cluster_matlab');
    fdef = fullfile(out,'results_matlab');
    op = struct('stage','all','trials',C.trials,'runs',C.runs,'seed',C.seed0,'tuneN',true,'maxfe',[], ...
                'nhidden',[],'gpu',0,'workers',0,'searchDir',sdef,'finalDir',fdef);
    if mod(numel(varargin),2) ~= 0, error('ann_run:args','opciones en pares nombre,valor'); end
    for i = 1 : 2 : numel(varargin)
        if ~isfield(op,varargin{i}), error('ann_run:args','opcion desconocida: %s',varargin{i}); end
        op.(varargin{i}) = varargin{i+1};
    end
    if getenv_true('ANN_GPU'), op.gpu = 1; end
    algo = upper(algo);
    if isempty(ann_combos({algo},ds))
        error('ann_run:combo','%s no esta habilitado para ds%d (ver ann_combos.m)',algo,ds);
    end
    if ~ismember(op.stage,{'all','search','final'}), error('ann_run:stage','stage: all | search | final'); end
    t0 = tic;
    fprintf('=== %s ds%d | stage=%s | MATLAB %s | %s ===\n',algo,ds,op.stage,version,datestr(now));

    N = C.popsize; params = struct(); best = struct([]);
    hasSearch = ~isempty(ann_space(algo,op.tuneN));
    if any(strcmp(op.stage,{'all','search'}))
        best = ann_search(algo, ds, op.searchDir, 'trials',op.trials,'tuneN',op.tuneN,'maxfe',op.maxfe, ...
                          'gpu',op.gpu,'workers',op.workers,'nhidden',op.nhidden);
    end
    if any(strcmp(op.stage,{'all','final'}))
        if hasSearch
            if isempty(best), best = best_from_log(algo, ds, op); end
            N = best.N; params = best.params;
        end
        maxfe = op.maxfe; if isempty(maxfe), maxfe = C.finalMaxFE(ds); end
        outDir = fullfile(op.finalDir,sprintf('ds%d_%s_matlab',ds,lower(algo)));
        if ~exist(outDir,'dir'), mkdir(outDir); end
        pf = fullfile(outDir,'params.json');
        p = params; p.N = N; p.maxfe = maxfe;
        fid = fopen(pf,'w'); fprintf(fid,'%s',jsonencode(p)); fclose(fid);
        fprintf('FINAL %s ds%d: N=%d maxFE=%d %d corridas, %d ocultas, semillas %d-%d -> %s\n', ...
                algo,ds,N,maxfe,op.runs,C.finalNH,op.seed,op.seed+op.runs-1,outDir);
        ann_final(algo, ds, C.finalNH, N, maxfe, op.seed, op.runs, pf, outDir, op.gpu);
    end
    fprintf('=== %s ds%d terminado en %.1f min ===\n',algo,ds,toc(t0)/60);
end

function best = best_from_log(algo, ds, op)
%   Recupera la mejor configuracion de un estudio ya terminado (stage 'final' sin repetir la busqueda).
    f = fullfile(op.searchDir,sprintf('matlab_bo_%s_ds%d.csv',algo,ds));
    if ~exist(f,'file'), error('ann_run:nosearch','Falta la busqueda de %s ds%d (%s). Corra primero stage=search.',algo,ds,f); end
    best = ann_search(algo, ds, op.searchDir, 'trials',0,'tuneN',op.tuneN,'maxfe',op.maxfe,'nhidden',op.nhidden,'verbose',false);
    if best.n < op.trials
        error('ann_run:partial','La busqueda de %s ds%d tiene %d de %d trials: terminela (stage=search) antes de las finales',algo,ds,best.n,op.trials);
    end
end

function t = getenv_true(name)
    v = getenv(name); t = ~isempty(v) && ~strcmp(v,'0');
end
