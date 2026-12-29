function x = ann_tpe(V, X, y, nStartup)
%ann_tpe  Siguiente punto de la busqueda: TPE univariado (estimadores de Parzen), maximizando y.
%   V  espacio de ann_space; X  n x d valores ya evaluados (en unidades reales); y  n x 1 (HV medio).
%   Devuelve x, struct con un campo por variable. Usa rand (el llamador fija la semilla con rng).
%
%   Es una reimplementacion propia, sin toolboxes, del TPE de Optuna (el que usa la busqueda de la SNN en
%   C++), con sus mismos valores por defecto: nStartup=10 trials aleatorios, gamma = min(ceil(0.1 n), 25)
%   (los "buenos"), 24 candidatos por variable, componentes gaussianas con el ancho de vecinos de hyperopt
%   y un componente previo uniforme. NO es identica a Optuna (pesos uniformes en vez de los de Optuna, sin
%   truncar las muestras exactamente igual, otra fuente de numeros aleatorios): declararlo al reportar.
    if nargin < 4, nStartup = 10; end
    d = numel(V);
    n = size(X,1);
    u = zeros(1,d);
    if n < nStartup
        u = rand(1,d);
    else
        U = zeros(n,d);
        for j = 1 : d
            U(:,j) = to_unit(V(j), X(:,j));
        end
        ng = min(ceil(0.1*n), 25);
        [~,ord] = sort(y(:),'descend');
        good = ord(1:ng);
        bad  = ord(ng+1:end);
        for j = 1 : d
            [mg,sg] = parzen(U(good,j));
            [mb,sb] = parzen(U(bad,j));
            cand = zeros(24,1);
            for c = 1 : 24
                cand(c) = draw(mg,sg);
            end
            score = logpdf(cand,mg,sg) - logpdf(cand,mb,sb);
            [~,b] = max(score);
            u(j) = cand(b);
        end
    end
    x = struct();
    for j = 1 : d
        x.(V(j).name) = from_unit(V(j), u(j));
    end
end

function u = to_unit(v, x)
    if v.islog, u = (log(x)-log(v.lo))/(log(v.hi)-log(v.lo));
    else,       u = (x-v.lo)/(v.hi-v.lo);
    end
    u = min(max(u,0),1);
end

function x = from_unit(v, u)
    if v.islog, x = exp(log(v.lo) + u*(log(v.hi)-log(v.lo)));
    else,       x = v.lo + u*(v.hi-v.lo);
    end
    if v.isint, x = min(max(round(x),v.lo),v.hi); end
end

function [mu,sg] = parzen(obs)
%   Componentes: una gaussiana por observacion + un previo (media 0.5, sigma 1). Pesos uniformes.
    obs = obs(:);
    k   = numel(obs);
    mu  = [obs; 0.5];
    [s,ord] = sort(mu);
    lo  = [0; s(1:end-1)];                 % vecino izquierdo (0 en el borde)
    hi  = [s(2:end); 1];                   % vecino derecho (1 en el borde)
    w   = max(s-lo, hi-s);
    sig = zeros(size(mu));
    sig(ord) = w;
    maxs = 1;
    mins = 1/min(100, 1+k+1);
    sg  = min(max(sig,mins),maxs);
    sg(end) = 1;                            % el previo es ancho
end

function v = draw(mu,sg)
    m = numel(mu);
    i = min(m, 1+floor(rand*m));
    for t = 1 : 100
        v = mu(i) + sg(i)*randn;
        if v >= 0 && v <= 1, return; end
    end
    v = min(max(v,0),1);
end

function lp = logpdf(x,mu,sg)
%   Mezcla de gaussianas truncadas a [0,1], pesos iguales.
    m  = numel(mu);
    p  = zeros(size(x));
    for i = 1 : m
        z  = 0.5*(erf((1-mu(i))/(sg(i)*sqrt(2))) - erf((0-mu(i))/(sg(i)*sqrt(2))));
        p  = p + exp(-0.5*((x-mu(i))/sg(i)).^2)/(sg(i)*sqrt(2*pi))/max(z,eps);
    end
    lp = log(p/m + realmin);
end
