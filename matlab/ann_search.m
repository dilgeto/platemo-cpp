function best = ann_search(algo, ds, searchDir, varargin)
%ann_search  Busqueda de hiperparametros de un algoritmo ORIGINAL de PlatEMO sobre Sparse_NN (solo MATLAB).
%
%   best = ann_search(algo, ds, searchDir, 'trials',60, 'tuneN',true, 'maxfe',[], 'gpu',0, 'workers',0)
%
%   Cada trial evalua UNA configuracion en las redes ocultas de ann_config (20/40/80; ds8: 20/40) con la
%   semilla = numero de trial, y el objetivo es el HV medio (se maximiza), como en bayesian_search.py.
%   El estudio vive en <searchDir>/matlab_bo_<ALGO>_ds<ds>.csv, una fila por trial terminado, escrita al
%   acabar cada trial: si el proceso muere, repetir el mismo comando continua donde quedo ('trials' es el
%   total por estudio). Los puntos los propone ann_tpe (TPE propio, sin toolboxes).
%   'workers' > 0 evalua las redes ocultas de un trial en paralelo con parfor (Parallel Computing Toolbox);
%   con 0 (por defecto) todo es serie y no abre ningun pool.
%   best: struct con trial, hv, N, params, x (valores buscados), n (trials hechos). Vacio si el algoritmo no tiene nada que buscar.
    C  = ann_config();
    op = struct('trials',C.trials,'tuneN',true,'maxfe',[],'gpu',0,'workers',0,'nhidden',[],'verbose',true);
    op = parse_opts(op,varargin);
    algo = upper(algo);
    V = ann_space(algo, op.tuneN);
    best = struct([]);
    if isempty(V)
        fprintf('SKIP  %s ds%d: sin hiperparametros que buscar (usa valores por defecto, N=%d)\n',algo,ds,C.popsize);
        return
    end
    if ~isempty(op.nhidden), nhs = op.nhidden;
    elseif ds == 8,          nhs = C.searchNH8;
    else,                    nhs = C.searchNH;
    end
    maxfe = op.maxfe; if isempty(maxfe), maxfe = C.searchMaxFE(ds); end
    if ~exist(searchDir,'dir'), mkdir(searchDir); end
    name = sprintf('matlab_bo_%s_ds%d',algo,ds);
    file = fullfile(searchDir,[name '.csv']);
    meta = fullfile(searchDir,[name '.json']);
    check_meta(meta, struct('maxfe',maxfe,'nhiddens',nhs,'tuneN',op.tuneN,'names',{{V.name}}), name);

    names = {V.name};
    nh_cols = arrayfun(@(h) sprintf('hv_nh%d',h), nhs, 'UniformOutput',false);
    if ~exist(file,'file')
        fid = fopen(file,'w'); fprintf(fid,'%s\n',strjoin([{'trial'},names,nh_cols,{'mean_hv','time_s'}],',')); fclose(fid);
    end
    H = read_log(file);                        % filas: trial, valores..., hv por red, media, tiempo
    nv = numel(V); nn = numel(nhs);
    while size(H,1) < op.trials
        k = size(H,1);                         % numero de trial (0-based) = semilla de evaluacion
        rng(42 + k);                           % semilla de la propuesta, como Optuna (42 + trials previos)
        if k == 0, X = zeros(0,nv); y = zeros(0,1); else, X = H(:,2:1+nv); y = H(:,2+nv+nn); end
        x = ann_tpe(V, X, y, C.nStartup);
        [N, params] = ann_decode(algo, op.tuneN, x, C.popsize);
        hv = zeros(1,nn); t0 = tic;
        if op.workers > 0
            parfor (i = 1:nn, op.workers)
                R = safe_one(algo, ds, nhs(i), N, maxfe, k, params, op.gpu, file);
                hv(i) = R.hv;
            end
        else
            for i = 1 : nn
                R = safe_one(algo, ds, nhs(i), N, maxfe, k, params, op.gpu, file);
                hv(i) = R.hv;
            end
        end
        if any(~isfinite(hv)), error('ann_search:hv','%s trial %d: HV no finito (%s)',name,k,mat2str(hv)); end
        row = [k, cellfun(@(nm) x.(nm), names), hv, mean(hv), toc(t0)];
        fid = fopen(file,'a'); fprintf(fid,'%s\n',strjoin(arrayfun(@(v) sprintf('%.17g',v),row,'UniformOutput',false),',')); fclose(fid);
        H = [H; row]; %#ok<AGROW>
        if op.verbose
            fprintf('[%s] trial %d N=%d %s HVs=%s mean=%.4f (%.0fs)\n',name,k,N,params_str(params),mat2str(hv,4),mean(hv),toc(t0));
        end
    end
    if isempty(H), error('ann_search:vacio','%s: el estudio no tiene trials',name); end
    [~,i] = max(H(:,2+nv+nn));                 % el primero en caso de empate, como Optuna
    x = struct(); for j = 1 : nv, x.(names{j}) = H(i,1+j); end
    [N, params] = ann_decode(algo, op.tuneN, x, C.popsize);
    best = struct('trial',H(i,1),'hv',H(i,2+nv+nn),'N',N,'params',params,'x',x,'n',size(H,1));
    if op.verbose, fprintf('DONE  %s  trials=%d best trial %d mean_HV=%.6f N=%d %s\n',name,size(H,1),best.trial,best.hv,N,params_str(params)); end
end

function H = read_log(file)
%   Lee el CSV del estudio (cabecera + filas numericas) sin dlmread/readmatrix: dlmread falla en R2023a con un
%   archivo que solo tiene la cabecera. H: una fila por trial terminado.
    lines = strsplit(strtrim(fileread(file)), sprintf('\n'));
    ncol  = numel(strfind(lines{1},',')) + 1;
    lines = lines(2:end);
    lines = lines(~cellfun(@isempty,strtrim(lines)));
    H = zeros(numel(lines),ncol);
    for i = 1 : numel(lines)
        v = str2double(strsplit(strtrim(lines{i}),','));
        if numel(v) ~= ncol || any(isnan(v))
            error('ann_search:log','%s: la fila %d esta incompleta o corrupta; borre esa linea y reanude',file,i+1);
        end
        H(i,:) = v;
    end
end

function check_meta(meta, cfg, name)
%   Un estudio no se mezcla con otra configuracion: si cambian maxFE, redes ocultas o espacio, error.
    if exist(meta,'file')
        old = jsondecode(fileread(meta));
        if old.maxfe ~= cfg.maxfe || ~isequal(old.nhiddens(:)',cfg.nhiddens(:)') || old.tuneN ~= cfg.tuneN || ...
                ~isequal(old.names(:)',cfg.names(:)')
            error('ann_search:meta','%s: el estudio existente se creo con otra configuracion (maxfe=%d, ocultas=%s); use otra carpeta',name,old.maxfe,mat2str(old.nhiddens(:)'));
        end
    else
        fid = fopen(meta,'w'); fprintf(fid,'%s',jsonencode(cfg)); fclose(fid);
    end
end

function s = params_str(p)
    f = fieldnames(p); s = '';
    for i = 1 : numel(f), s = [s sprintf('%s=%.4g ',f{i},p.(f{i}))]; end %#ok<AGROW>
end

function op = parse_opts(op, args)
    if mod(numel(args),2) ~= 0, error('ann_search:args','opciones en pares nombre,valor'); end
    for i = 1 : 2 : numel(args)
        if ~isfield(op,args{i}), error('ann_search:args','opcion desconocida: %s',args{i}); end
        op.(args{i}) = args{i+1};
    end
end

function R = safe_one(algo, ds, nh, N, maxfe, k, params, gpu, file)
% Una corrida de busqueda. Si el algoritmo ORIGINAL se cae (p. ej. DKCA con 0 dimensiones tras la reduccion, que
% ocurre al azar), el fallo cuenta como HV = 0 (el peor) y queda anotado en <estudio>_fallos.txt. Sin esto un solo
% fallo tumbaria el estudio y, como la semilla de cada trial es su numero, reanudar repetiria el mismo fallo.
    try
        R = ann_one(algo, ds, nh, N, maxfe, k, params, gpu);
    catch err
        R = struct('hv',0,'time',0);
        msg = strrep(err.message, sprintf('\n'), ' ');
        fprintf('FALLO %s ds%d trial %d nh=%d N=%d: %s (HV=0)\n',algo,ds,k,nh,N,msg);
        ff = fopen(strrep(file,'.csv','_fallos.txt'),'a');
        if ff > 0, fprintf(ff,'trial %d nh=%d N=%d %s: %s\n',k,nh,N,params_str(params),msg); fclose(ff); end
    end
end
