function V = ann_space(algo, tuneN)
%ann_space  Espacio de busqueda de un algoritmo: struct array con name, lo, hi, isint, islog.
%   Mismo espacio que suggest() de matlab_ann.py: N (30-200, log) + los parametros NATIVOS del original.
%   disC/disM/proM no se buscan: el original los fija dentro de los operadores.
    if nargin < 2, tuneN = true; end
    V = struct('name',{},'lo',{},'hi',{},'isint',{},'islog',{});
    if tuneN, V(end+1) = mk('N',30,200,true,true); end
    switch upper(algo)
        case 'SNSGAII',    V(end+1) = mk('sLower',0.50,0.95,false,false);  V(end+1) = mk('sGap',0.05,0.30,false,false);
        case 'SECSO',      V(end+1) = mk('LMax',0.10,0.90,false,false);    V(end+1) = mk('LMinFrac',0.0,0.5,false,false);
        case 'TSSPARSEEA', V(end+1) = mk('r_eva',0.05,0.50,false,false);   V(end+1) = mk('nGroup',10,100,true,false);
        case 'DKCA',       V(end+1) = mk('t',0.10,0.90,false,false);       V(end+1) = mk('k',2,10,true,false);
        case {'MOEACKF','PMMOEA','SPARSEEA2','SLMEA'}   % sin parametros nativos (SLMEA solo useGPU, que no es hiperparametro)
        otherwise, error('ann_space:algo','Algoritmo desconocido: %s',algo);
    end
end

function s = mk(name,lo,hi,isint,islog)
    s = struct('name',name,'lo',lo,'hi',hi,'isint',isint,'islog',islog);
end
