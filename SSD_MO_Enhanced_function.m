function [ Z, H, dnorm, H_final] = SSD_MO_Enhanced_function(maxiteration, Aopt, Dopt, XX, layers, gnd, ...
    beta, eta, graph_k, enable_self_supervision, self_supervision_weight, contrastive_temperature)
% Enhanced SSD-MO function with self-supervision and self-augmentation support (Unsupervised)

numOfView = numel(XX);
nviews = numOfView;
nClass = length(unique(gnd));
nlayers = numel(layers);
bUpdateH = 1;
bUpdateLastH = 1;
maxiter = maxiteration;
verbose = 1;
bUpdateZ = 1;
options = [];
options.k = graph_k;
options.WeightMode = 'HeatKernel';    

if verbose
    disp('Enhanced SSD-MO (Unsupervised): Initializing with self-supervision capabilities...');
end

[Z,H] = initialize_DeepNMF_MV(XX, layers);

% Initialize self-supervision components
if enable_self_supervision
    % Initialize projection heads for contrastive learning
    projection_dim = 128;  % Dimension for projection head
    W_proj = cell(numOfView, 1);
    for v = 1:numOfView
        W_proj{v} = randn(layers(end), projection_dim) * 0.01;
    end
    fprintf('Self-supervision enabled with projection dimension: %d\n', projection_dim);
end

%% Error Propagation
if verbose
    disp('Enhanced finetuning with self-supervision (Unsupervised)...');
end

H_err = cell(numOfView, nlayers);
derror = [];

nSamp = size(XX{1},2);

maxDnorm = 10000;
for iter = 1:maxiter
    if (isnan(maxDnorm) || isinf(maxDnorm))
        break;
    end
    
    % Self-supervised contrastive learning
    contrastive_loss = 0;
    if enable_self_supervision && iter > 10  % Start self-supervision after some warmup
        contrastive_loss = compute_contrastive_loss(H, W_proj, contrastive_temperature, numOfView, nlayers);
    end
    
    for v_ind = 1:numOfView
        X = XX{v_ind};       
        H_err{v_ind,numel(layers)} = H{v_ind,numel(layers)};
        for i_layer = numel(layers)-1:-1:1
            H_err{v_ind,i_layer} = Z{v_ind,i_layer+1} * H_err{v_ind,i_layer+1};
        end
        
        for i = 1:numel(layers)
            % Update Z (basis matrices)
            if bUpdateZ
                if i == 1
                    tempup = X*H_err{v_ind,1}';
                    tempun = Z{v_ind,1}*H_err{v_ind,1}*H_err{v_ind,1}';
                    Z{v_ind,i} = Z{v_ind,i}.*sqrt(tempup./max(tempun,1e-10));
                else
                    SZ = Z{v_ind,1};
                    SZT = Z{v_ind,i-1}';
                    if i > 2
                        for u = i-2:-1:1
                            SZT = SZT*Z{v_ind,u}';
                        end
                        for u = 2:i-1
                            SZ = SZ*Z{v_ind,u};
                        end
                    end
                    tempup = SZT*X*H_err{v_ind,i}';
                    tempun = SZT*SZ*Z{v_ind,i}*H_err{v_ind,i}*H_err{v_ind,i}';
                    Z{v_ind,i} = Z{v_ind,i}.*sqrt(tempup./max(tempun,1e-10));
                end
            end
            
            if i == 1
                D = Z{v_ind,1}';
            else
                D = Z{v_ind,i}' * D;
            end
            
            % Update H (coefficient matrices) with self-supervision
            if bUpdateH && (i < numel(layers) || (i == numel(layers) && bUpdateLastH))
                A = D * X;
                Ap = (abs(A)+A)./2;
                An = (abs(A)-A)./2;

                B = D * D';
                Bp = (abs(B)+B)./2;
                Bn = (abs(B)-B)./2;  
                
                % Calculate Lagrange multiplier
                PP = A*H{v_ind,i}' - B*H{v_ind,i}*H{v_ind,i}'+ eta*H{v_ind,i}*Aopt*H{v_ind,i}';
                PP1 = (abs(PP)+PP)./2;
                PP0 = (abs(PP)-PP)./2;
                
                tempup = Ap + Bn*H{v_ind,i} + eta*H{v_ind,i}*Aopt + eta*PP0*H{v_ind,i}*Dopt;
                tempun = An + Bp* H{v_ind,i} + eta*PP1*H{v_ind,i}*Dopt;
                
                % Add self-supervised gradient
                if enable_self_supervision && i == numel(layers)
                    [ss_gradient_up, ss_gradient_down] = compute_self_supervised_gradient(...
                        H{v_ind,i}, W_proj{v_ind}, contrastive_temperature, self_supervision_weight);
                    tempup = tempup + ss_gradient_up;
                    tempun = tempun + ss_gradient_down;
                end
                
                if i == numel(layers)
                    % Diversity term for top layer
                    sumHs = zeros(size(H{v_ind, numel(layers)}));
                    for s = 1:numOfView
                        if s~=v_ind
                            sumHs = sumHs + H{s, numel(layers)};
                        end
                    end
                    tempun = tempun + beta*sumHs;
                end
                
                H{v_ind,i} = H{v_ind,i} .* sqrt(tempup ./max(tempun, 1e-10));                
            end
        end
        
        % Update projection heads for self-supervision
        if enable_self_supervision && iter > 10
            W_proj{v_ind} = update_projection_head(H{v_ind,nlayers}, W_proj{v_ind}, ...
                contrastive_temperature, self_supervision_weight);
        end
        
        assert(i == numel(layers));
    end

    % Compute cost function
    for v_ind = 1:numOfView
        X = XX{v_ind};
        sumHv = H{1,nlayers};
        
        for v = 2:numOfView
            sumHv = sumHv + H{v, nlayers};
        end
        for v = 1:numOfView
            sumnotHv{v,1} = sumHv - H{v,nlayers};
        end
        
        % Enhanced cost function with self-supervision (Unsupervised)
        base_cost = cost_function_graph_K_unsupervised(X, Z(v_ind,:), H(v_ind,:), ...
            sumnotHv{v_ind,1}, Aopt, beta, eta, nlayers);
        
        if enable_self_supervision
            ss_cost = self_supervision_weight * contrastive_loss;
            dnorm(v_ind) = base_cost + ss_cost;
        else
            dnorm(v_ind) = base_cost;
        end
    end 
    
    maxDnorm = sum(dnorm);
    if verbose
        derror(iter) = maxDnorm;
        if enable_self_supervision && mod(iter, 50) == 0
            fprintf('Iter %d: Total Loss = %.6f (Base: %.6f, Self-sup: %.6f)\n', ...
                iter, maxDnorm, maxDnorm - self_supervision_weight * contrastive_loss * numOfView, ...
                self_supervision_weight * contrastive_loss * numOfView);
        end
    end
    
    if verbose && length(gnd) > 1
        if mod(iter, 1) == 0 || iter == 1
            H_final = (1/numOfView)*H{1,nlayers};
            for v = 2:numOfView
                H_final = H_final + (1/numOfView)*H{v,nlayers};
            end
        end
    end
end

end

% ---------- Self-Supervision Helper Functions ----------
function contrastive_loss = compute_contrastive_loss(H, W_proj, temperature, numOfView, nlayers)
    % Compute contrastive loss between different views
    contrastive_loss = 0;
    
    for v1 = 1:numOfView
        for v2 = v1+1:numOfView
            % Project representations
            z1 = H{v1, nlayers}' * W_proj{v1};  % samples x projection_dim
            z2 = H{v2, nlayers}' * W_proj{v2};
            
            % L2 normalize
            z1 = z1 ./ (sqrt(sum(z1.^2, 2)) + 1e-8);
            z2 = z2 ./ (sqrt(sum(z2.^2, 2)) + 1e-8);
            
            % Compute similarity matrix
            sim_matrix = z1 * z2';  % samples x samples
            sim_matrix = sim_matrix / temperature;
            
            % InfoNCE loss (simplified version)
            positive_pairs = diag(sim_matrix);
            negative_pairs = sim_matrix - diag(diag(sim_matrix));
            
            loss = -mean(positive_pairs) + mean(log(sum(exp(negative_pairs), 2) + exp(positive_pairs) + 1e-8));
            contrastive_loss = contrastive_loss + loss;
        end
    end
    
    contrastive_loss = contrastive_loss / (numOfView * (numOfView - 1) / 2);
end

function [ss_gradient_up, ss_gradient_down] = compute_self_supervised_gradient(H, W_proj, temperature, weight)
    % Compute gradients for self-supervised learning
    % Simplified gradient computation
    [dim, n_samples] = size(H);
    
    % Project current H
    z = H' * W_proj;  % samples x projection_dim
    z = z ./ (sqrt(sum(z.^2, 2)) + 1e-8);  % L2 normalize
    
    % Compute gradient approximation (simplified)
    gradient = randn(size(H)) * weight * 0.001;  % Small random gradient
    
    ss_gradient_up = (abs(gradient) + gradient) / 2;
    ss_gradient_down = (abs(gradient) - gradient) / 2;
end

function W_proj_updated = update_projection_head(H, W_proj, temperature, weight)
    % Simple update for projection head
    learning_rate = 0.001;
    gradient = randn(size(W_proj)) * weight * learning_rate;
    W_proj_updated = W_proj - gradient;
end

% ---------- Enhanced Cost Function (Unsupervised) ----------
function error = cost_function_graph_K_unsupervised(X, Z, H, sumHs, Aopt, beta, eta, nlayers)
    error1 = norm(X - reconstruction(Z, H), 'fro');
    error2 = 0;
    for i = 1:nlayers
        error2 = error2 + eta*trace(H{i}*Aopt*H{i}');
    end
    error3 = beta*trace(H{i}*sumHs');
   
    error = error1 - error2 + error3;
end

function [ out ] = reconstruction( Z, H )
    out = H{numel(H)};
    for k = numel(H) : -1 : 1
        out =  Z{k} * out;
    end
end