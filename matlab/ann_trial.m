function ann_trial(algo, ds, nHidden, N, maxFE, seed, paramsFile, outFile, useGPU)
%ann_trial  Un trial de Optuna para UNA red oculta: corre ann_one y escribe {"hv":..} en outFile.
%   El orquestador (matlab_ann.py) lanza un proceso por (trial x nHidden) y promedia, como el C++.
    params = struct();
    if ~isempty(paramsFile)
        params = jsondecode(fileread(paramsFile));
    end
    if nargin < 9, useGPU = 0; end
    R = ann_one(algo, ds, nHidden, N, maxFE, seed, params, useGPU);
    fid = fopen(outFile,'w');
    fprintf(fid,'%s',jsonencode(struct('hv',R.hv,'time',R.time,'fe',R.fe,'D',R.D)));
    fclose(fid);
end
