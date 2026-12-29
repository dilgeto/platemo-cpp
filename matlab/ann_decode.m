function [N, params] = ann_decode(algo, tuneN, x, popsize)
%ann_decode  Valores buscados (struct x con los campos de ann_space) -> (N, params nativos para ann_one).
%   Mismo mapeo que suggest()/params_from_best() de matlab_ann.py.
    if nargin < 4, popsize = 100; end
    if tuneN, N = round(x.N); else, N = popsize; end
    % Restricciones de N del codigo ORIGINAL (no se toca PlatEMO; se usa N+1 y se declara en la metodologia):
    %   S-ECSO: se cae con N multiplo de 3 (ECSO.m: el subenjambre 2 tiene N/3-1 particulas y el bucle recorre N/3).
    %   PM-MOEA: exige N par (Operator.m parte los padres en N/2; con N impar da 'Size inputs must be integers').
    if strcmpi(algo,'SECSO')  && mod(N,3) == 0, N = N + 1; end
    if strcmpi(algo,'PMMOEA') && mod(N,2) == 1, N = N + 1; end
    params = struct();
    switch upper(algo)
        case 'SNSGAII'
            params.sLower = x.sLower;
            params.sUpper = min(x.sLower + x.sGap, 1.0);
        case 'SECSO'
            params.LMax = x.LMax;
            params.LMin = x.LMax * x.LMinFrac;
        case 'TSSPARSEEA'
            params.r_eva  = x.r_eva;
            params.nGroup = round(x.nGroup);
        case 'DKCA'
            params.t = x.t;
            params.k = round(x.k);
    end
end
