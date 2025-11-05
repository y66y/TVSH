function [Q, Z] = TVSH(X, G, K, lambda1, lambda2, lambda3, maxIter)
% Input:
% X - data matrix (D x N)
% G - TVS matrix
% K - number of clusters
% lambda1, lambda2, lambda3 - regularization parameters
% maxIter - maximum number of iterations
% Output:
% Q - cluster assignments
% Z - similarity matrix

[~, N] = size(X);

% Initialize G, F, H, Z, Q
F = ones(N, N);
rho = 1.1;
gamma = 0.1;
Z = cosineDistance(X); % Initialize similarity matrix Z with cosine similarity
H = Z * G;
Q = kmeansInit(X, K); % Initialize Q with K-means

iter = 0;
% Iterate until convergence
while (iter < maxIter)
    disp(['iteration is ', num2str(iter)])
    % Solve for Z
    Z = solveZ(X, Z, H, F, G, Q, lambda1, lambda3, gamma);

    % Project Z to feasible set
    Z = projectZ(Z);

    % Solve for H
    H = solveH(Z, F, G, lambda2, gamma);

    % Update F and gamma
    F = F + gamma * (H - Z * G);
    gamma = rho * gamma;

    % Update Q
    Q = updateQ(Z, Q, K, G, gamma);
    
    % Check convergence
    if checkConvergence(X, Z, Q, lambda1, lambda2, lambda3, G, H, F, gamma)
        break;
    end
    iter = iter + 1;
end

end


function Q = kmeansInit(X, K)
% Initialize Q using K-means
[Q, ~] = kmeans(X', K);
Q = clusterToOnehot(Q, K);
end

function Z = solveZ(X, Z, H, F, G, Q, lambda1, lambda3, gamma)
% Define variables
E = ones(size(Z));
Theta = computeTheta(Q);

% Solve Sylvester equation for Z
A = 2 * X' * X;
B = 2 * lambda1 * E + gamma * (G * G');
C = F * G' + gamma * H * G' + 2 * X' * X - lambda3 * (Theta .* sign(Theta .* Z));

% Bartels-Stewart algorithm to solve Sylvester equation
[Q_A, T_A] = schur(A, 'complex');
[Q_B, T_B] = schur(B, 'complex');
C_prime = Q_A' * C * Q_B;
Z_prime = sylvester(T_A, T_B, C_prime);
Z = Q_A * Z_prime * Q_B';
end

function Z = projectZ(Z)
% Project Z to feasible set
Z = max(Z, 0);
Z(logical(eye(size(Z)))) = 0;
end

function H = solveH(Z, F, G, lambda2, gamma)
P = Z * G - (1 / gamma) * F;
H = zeros(size(Z));
for i = 1:size(Z, 1)
    pi = P(:, i);
    if norm(pi) > lambda2 / gamma
        H(:, i) = (norm(pi) - lambda2 / gamma) / norm(pi) * pi;
    else
        H(:, i) = 0;
    end
end
end

function Q = updateQ(Z, Q, K, G, gamma)
% Update Q using spectral clustering
L = computeLaplacian(Z);

[V, ~] = eigs(L, K, 1e-3);
[Q,~] = Temporal_Kmeans(V, K, gamma, G, onehotToCluster(Q), size(V, 1));
end

function L = computeLaplacian(Z)
    % Compute weighted adjacency matrix W
    W = (abs(Z) + abs(Z')) / 2;
    
    % Compute degree vector d
    d = sum(W, 2);
    
    % Handle the case where degree is zero to avoid division by zero
    % Replace zero degree with a small positive value eps (MATLAB's smallest positive number)
    d(d == 0) = eps;
    
    % Construct degree matrix D
    D = diag(d);
    
    % Compute D^{-0.5}
    D_inv_sqrt = diag(1 ./ sqrt(d));
    
    % Compute normalized Laplacian matrix L
    L = eye(size(W)) - D_inv_sqrt * W * D_inv_sqrt;
end


function converged = checkConvergence(X, Z, Q, lambda1, lambda2, lambda3, G, H, F, gamma)
% Check convergence criteria
J = computeObjective(X, Z, Q, lambda1, lambda2, lambda3, G, H, F, gamma);
% Add your convergence check logic here
converged = false; % Placeholder, replace with actual convergence logic
end

function J = computeObjective(X, Z, Q, lambda1, lambda2, lambda3, G, H, F, gamma)
% Compute the objective function value
Theta = computeTheta(Q);
J = norm(X - X * Z, 'fro')^2 + lambda1 * norm(Z' * Z, 1) + lambda2 * sum(sqrt(sum(H.^2, 2))) + lambda3 * norm(Theta .* Z, 1);
end

function Theta = computeTheta(Q)
% Compute Theta matrix
Theta = zeros(size(Q, 1));
for i = 1:size(Q, 1)
    for j = 1:size(Q, 1)
        Theta(i, j) = norm(Q(i,:) - Q(j,:), 2)^2 / 2;
    end
end
end

function Ni = temporalNeighbors(X, i, N)
% Find temporal neighbors
Ni = []; % Initialize neighbor index list
% Add your logic to compute temporal neighbors here
end

function C = computeClusters(Q, K)
% Compute final cluster assignments
C = kmeans(Q, K);
end

function D = cosineDistance(X)
% Input:
% X - data matrix (D x N)
% Output:
% D - cosine distance matrix (N x N)

% Normalize the columns of X
X_norm = sqrt(sum(X.^2, 1));
X_normalized = bsxfun(@rdivide, X, X_norm);

% Compute the cosine similarity matrix
S = X_normalized' * X_normalized;

% Convert cosine similarity to cosine distance
D = 1 - S;
end

function Q_onehot = clusterToOnehot(cluster_labels, K)
% Input:
% cluster_labels - a vector of cluster assignments (length N)
% K - number of clusters
% Output:
% Q_onehot - one-hot encoded matrix (N x K)

% Number of samples
N = length(cluster_labels);

% Initialize the one-hot encoded matrix with zeros
Q_onehot = zeros(N, K);

% For each sample, set the corresponding cluster column to 1
for i = 1:N
    Q_onehot(i, cluster_labels(i)) = 1;
end
end

function cluster_labels = onehotToCluster(Q_onehot)
% Input:
% Q_onehot - one-hot encoded matrix (N x K)
% Output:
% cluster_labels - a vector of cluster assignments (length N)

% Find the indices of the maximum values in each row
[~, cluster_labels] = max(Q_onehot, [], 2);
end
function [Y,miu]=Temporal_Kmeans(X,K,gamma,G,initialAssign,N)
% X is N*D,initialAssign is N*1; initialAssign is N*D

if size(X,2)==N
    X=X';
end
if isvector(initialAssign)
    label_pred=initialAssign;
    n = length(unique(label_pred));
    Y=clusterToOnehot(label_pred,n);
else
    Y=initialAssign;
    if size(initialAssign,2)==N
        Y=Y';
    end
end
maxIter=50;
[N,D]=size(X);
Y=zeros(N,K);
miu=zeros(K,D);
%% Initialization
% Y = full(ind2vec(double(label_pred),n));
% Y=Y';
Y_pre=Y;


iter=0;
while true
    iter=iter+1;
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    %% subspace feature
    w=zeros(N,K);
    for k=1:K
        %     Xk=[];
        %     for i=1:N
        %     if Y(i,k)==1
        %         Xk=[Xk;X(i,:)];
        %     end
        %     end


        %
        nk=zeros(N,1);
        for j=1:N
            for i=1:N
                if Y(i,k)==1
                    if G(i,j)==1
                        nk(j)=nk(j)+1;
                    end
                end
            end
        end


        for i=1:N
            w(i,k)=Y(i,k)+gamma*nk(i);
        end

        fenzi=zeros(1,D);
        fenmu=0;
        for ii=1:N
            fenzi=fenzi+X(ii,:)*w(ii,k);
            fenmu=fenmu+w(ii,k);
        end
        m=fenzi/fenmu;
        miu(k,:)=m;

    end
    %% assign
    Assign=zeros(N,K);
    for i=1:N
        for k=1:K
            proj=X(i,:)'-miu(k,:)';
            p=0;

            for j=1:N
                if G(i,j)==1
                    p_=X(j,:)'-miu(k,:)';
                    p=p+norm(p_,2);
                end
            end
            Assign(i,k)=norm(proj,2)+gamma*p;
        end
    end
    Y=zeros(N,K);
    for i=1:N
        [~,ind]=min(Assign(i,:));
        Y(i,ind)=1;
    end


    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % 去掉全0列，找最大的列平分
    error_k=[];
    for k=1:K
        if sum(Y(:,k)==1)==0
            %  ind=round(rand(1,2)*(N-1)+1);
            %  ind=sort(ind);
            %  Y(ind(1):ind(2),k)=1;
            error_k=[error_k;k];
        end
    end
    if ~isempty(error_k)
        [~,ind]=max(sum(Y));
        ind_all=find(Y(:,ind));
        N_=length(ind_all);
        K_err=length(error_k)+1;
        N_per=round(N_/K_err);
        Y(:,ind)=0;
        for j=1:K_err-1
            a=(j-1)*N_per+1:j*N_per;
            Y(ind_all(a),error_k(j))=1;
        end
        Y(ind_all((K_err-1)*N_per+1:N_),ind)=1;
    end

    error= sum(sum(abs(Y-Y_pre)));
    % fprintf('Iteration %d: Error is %.2f\n',iter,error);
    if error<2 || iter>maxIter
        label_pred = vec2ind(Y')';
        length(unique(label_pred));
        break;
    else
        Y_pre=Y;
    end



end
if size(initialAssign,2)==N
    Y=Y';
end

    function Q_onehot = clusterToOnehot(cluster_labels, K)
        % Input:
        % cluster_labels - a vector of cluster assignments (length N)
        % K - number of clusters
        % Output:
        % Q_onehot - one-hot encoded matrix (N x K)

        % Number of samples
        N = length(cluster_labels);

        % Initialize the one-hot encoded matrix with zeros
        Q_onehot = zeros(N, K);

        % For each sample, set the corresponding cluster column to 1
        for i = 1:N
            Q_onehot(i, cluster_labels(i)) = 1;
        end
    end
    function cluster_labels = onehotToCluster(Q_onehot)
        % Input:
        % Q_onehot - one-hot encoded matrix (N x K)
        % Output:
        % cluster_labels - a vector of cluster assignments (length N)

        % Find the indices of the maximum values in each row
        [~, cluster_labels] = max(Q_onehot, [], 2);
    end
end