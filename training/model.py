
import numpy as np
import torch
import torch.nn as nn
import math
    
class DFALC(nn.Module):
    def __init__(self, params, conceptSize, roleSize, cEmb_init, rEmb_init, device, loss_weight, name="Godel", tnorm="godel", implication="R", lambda_hamacher=0.5, p_yager=2.0):
        super().__init__()
        self.params = params
        self.conceptSize, self.roleSize = conceptSize, roleSize
        self.device = device
        self.cEmb = nn.Parameter(torch.tensor(cEmb_init))
        self.rEmb = nn.Parameter(torch.tensor(rEmb_init))
        self.relu = torch.nn.ReLU()
        self.logic_name = name
        self.tnorm = tnorm.lower()  
        self.implication = implication.upper()  
        self.epsilon = 1e-2
        self.p = p_yager  
        self.lambda_hamacher = lambda_hamacher  
        self.tau = 0.1  
        self.box_dim = 2  
        self.gamma = nn.Parameter(torch.tensor(0.5))  
        self.value_clamp = 1e-3
        self.loss_weight = loss_weight


    def to_sparse(self, A):
        return torch.sparse_coo_tensor(np.where(A!=0),A[np.where(A!=0)],A.shape)
    
    def index_sparse(self, A, idx):
        return torch.where(A.indices[0] in idx)
    
    def pi_0(self, x):
        return (1-self.epsilon)*x+self.epsilon
    
    def pi_1(self, x):
        return (1-self.epsilon)*x
    
    
    def neg(self, x, negf):
        negf = negf.unsqueeze(1)
        negf2 = negf*(-2) + 1

        
        return negf2*x
        
    def t_norm(self, x, y):

        if self.tnorm == "godel":
            return torch.minimum(x, y)  # Gödel T-norm
        
        elif self.tnorm == "product":
            return torch.mul(x, y)  # Product T-norm
        
        elif self.tnorm == "lukas":
            return torch.maximum(torch.add(x, y) - 1, torch.tensor(0.0, device=x.device))  # Łukasiewicz T-norm
        
        elif self.tnorm == "yager":
            p = self.p
            one = torch.tensor(1.0, device=x.device)
            
            x = torch.clamp(x, 1e-6, 1.0 - 1e-6)
            y = torch.clamp(y, 1e-6, 1.0 - 1e-6)
            
            term = torch.pow(one - x, p) + torch.pow(one - y, p)
            term = torch.clamp(term, 1e-8, float('inf'))
            result = one - torch.pow(term, 1.0 / p)
            return torch.clamp(result, 0.0, 1.0)
        
        elif self.tnorm == "hamacher":
            epsilon = 1e-8
            x = torch.clamp(x, self.value_clamp, 1.0 - self.value_clamp)
            y = torch.clamp(y, self.value_clamp, 1.0 - self.value_clamp)
            
            numerator = x * y
            denominator = self.lambda_hamacher + (1 - self.lambda_hamacher) * (x + y - x * y) + epsilon
            return numerator / denominator
        

    def t_cnorm(self, x, y):
        if self.tnorm == "godel":
            return torch.maximum(x, y)  # Gödel T-conorm
        
        elif self.tnorm == "product":
            return torch.add(x, y) - torch.mul(x, y)  # Product T-conorm
        
        elif self.tnorm == "lukas":
            return torch.minimum(torch.add(x, y), torch.tensor(1.0, device=x.device))  # Łukasiewicz T-conorm
        
        elif self.tnorm == "yager":
            # Yager T-conorm
            p = self.p
            one = torch.tensor(1.0, device=x.device)
            
            x = torch.clamp(x, 1e-6, 1.0 - 1e-6)
            y = torch.clamp(y, 1e-6, 1.0 - 1e-6)
            
            # 计算 (x^p + y^p)^(1/p)
            term = torch.pow(x, p) + torch.pow(y, p)
            term = torch.clamp(term, 1e-8, float('inf'))
            result = torch.pow(term, 1.0 / p)
            return torch.clamp(result, 0.0, 1.0)
        
        elif self.tnorm == "hamacher":
            # Hamacher T-conorm with parameter λ
            epsilon = 1e-8
            x = torch.clamp(x, self.value_clamp, 1.0 - self.value_clamp)
            y = torch.clamp(y, self.value_clamp, 1.0 - self.value_clamp)
            
            numerator = x + y - (2 - self.lambda_hamacher) * x * y
            denominator = 1 - (1 - self.lambda_hamacher) * x * y + epsilon
            return numerator / denominator
        


    def forall(self, r, x):
        if self.logic_name in ["Godel", "Hierarchy", "Rule","Combined"]:
            return torch.min(self.t_cnorm(1-r,x.unsqueeze(1).expand(r.shape)),2).values

    def exist(self, r, x):
        if self.logic_name in ["Godel", "Hierarchy", "Rule","Combined"]:
            return torch.max(self.t_norm(r,x.unsqueeze(1).expand(r.shape)),2).values

    def L2(self, x, dim=1):
        return torch.sqrt(torch.sum((x)**2, dim))
    
    def L2_dist(self, x, y, dim=1):
        return torch.sqrt(torch.sum((x-y)**2, dim))
    
    def L1(self,x,dim=1):
        return torch.sum(torch.abs(x),dim)
    
    def L1_dist(self,x,y,dim=1):
        return torch.sum(torch.abs(x-y),dim)
    
    def compute_implication(self, x, y):

        if self.implication == "R":

            if self.tnorm == "godel":
                return torch.where(x <= y, torch.ones_like(x), y)
                
            elif self.tnorm == "product":
                epsilon = 1e-3  
                x_safe = torch.clamp(x, epsilon, 1.0 - epsilon)
                y_safe = torch.clamp(y, epsilon, 1.0 - epsilon)
                
                ratio = y_safe / x_safe
                ratio_clamped = torch.clamp(ratio, 0.0, 1e3)  
                result = torch.clamp(ratio_clamped, 0.0, 1.0)
                return result
                                 
            elif self.tnorm == "lukas":
                return torch.clamp(1 - x + y, 0.0, 1.0)
                
            elif self.tnorm == "yager":
                p = self.p
                epsilon = 1e-3  
                x = torch.clamp(x, epsilon, 1.0 - epsilon)
                y = torch.clamp(y, epsilon, 1.0 - epsilon)
                
                if p == 1.0: 
                    return torch.clamp(1 - x + y, 0.0, 1.0)
                elif p >= 10.0:  
                    return torch.where(x <= y, torch.ones_like(x), y)
                else:
                    x_complement = torch.clamp(1 - x, epsilon, 1.0 - epsilon)
                    y_complement = torch.clamp(1 - y, epsilon, 1.0 - epsilon)
                    
                    term1 = torch.pow(y_complement, p)
                    term2 = torch.pow(x_complement, p)
                    
                    diff = term1 - term2
                    positive_diff = torch.clamp(diff, 0.0, 1e6) 
                    
                    root_term = torch.pow(positive_diff + epsilon, 1.0 / p)
                    result = 1 - torch.clamp(root_term, 0.0, 1.0)
                    return torch.clamp(result, 0.0, 1.0)
                    
            elif self.tnorm == "hamacher":

                epsilon = 1e-3  
                x_safe = torch.clamp(x, epsilon, 1.0 - epsilon)
                y_safe = torch.clamp(y, epsilon, 1.0 - epsilon)
                
                denominator = self.lambda_hamacher + (1 - self.lambda_hamacher) * x_safe
                denominator = torch.clamp(denominator, epsilon, float('inf'))
                
                ratio = y_safe / denominator
                return torch.clamp(ratio, 0.0, 1.0)
                
            else:
                return torch.where(x <= y, torch.ones_like(x), y)
                
        elif self.implication == "S":
            
            return torch.maximum(1 - x, y)
        
        elif self.implication == "SIGMOID":
            s = 2.0
            s_tensor = torch.tensor(s, device=x.device, dtype=x.dtype)
            half_s = s / 2.0
            
            base_impl = torch.maximum(1 - x, y)  # Kleene-Dienes implication
            exp_half_s = torch.exp(torch.tensor(half_s, device=x.device, dtype=x.dtype))
            
            numerator = (1 + exp_half_s) * (1 / (1 + torch.exp(s_tensor * base_impl - half_s))) - 1
            denominator = exp_half_s - 1
            
            
            return numerator / denominator
        else:
            raise ValueError(f"Unknown implication type: {self.implication}")
    
    def HierarchyLoss(self, lefte, righte):
        
        if self.logic_name != "Hierarchy" and self.logic_name != "Combined":
            if len(lefte.shape) > 1:
                return torch.mean(self.L1(self.relu(lefte-righte)))
            else:
                return torch.mean(self.relu(lefte-righte))
        
        impl_result = self.compute_implication(lefte, righte)
        impl_loss = 1 - impl_result
        
        if len(lefte.shape) > 1:
            return torch.mean(self.L1(impl_loss))
        else:
            return torch.mean(impl_loss)

    def rule_based_loss(self, lefte, atype, righte, left, right, negf):
        loss = 0
        size = lefte.shape[-1]
        if atype == 0:                
            loss = torch.mean(self.L1((1-righte)*self.relu(lefte-righte)))        
                
        elif atype == 1:              
            loss = torch.mean(self.L1((1-righte)*self.relu(lefte-righte)))  

        elif atype == 2:
            loss = torch.mean(self.L1((1-righte)*self.relu(lefte-righte)))   

        elif atype == 3:
            loss = torch.mean(self.L1(torch.sum((1-self.rEmb[right[:,0]])*self.relu(self.t_norm(lefte.unsqueeze(-1).repeat(1,1,size),righte.unsqueeze(-2).repeat(1,size,1))-self.rEmb[right[:,0]]),dim=1)     +      lefte*self.relu(lefte-0.2)*self.relu(0.8-torch.sum(self.t_norm(righte.unsqueeze(-2).repeat(1,size,1),self.rEmb[right[:,0]]),dim=2))))

        
        elif atype == 4:                
            loss = torch.mean(self.L1((1-righte)*self.relu(0.8-righte)*self.relu(torch.sum(self.t_norm(lefte.unsqueeze(-1).repeat(1, 1, size),self.rEmb[right[:,0]]),dim=1)-0.8)))
                
        elif atype == 5:              
            loss = torch.mean(self.L1((1-righte)*self.relu(0.8-righte)*self.relu(torch.sum(self.t_norm(lefte.unsqueeze(-2).repeat(1,size,1),self.rEmb[left[:,0]]),dim=2)-0.8)))
            
        elif atype == 6:
            loss = torch.mean(self.L1((1-righte)*self.relu(0.8-righte)*self.relu(torch.sum(self.t_norm(lefte.unsqueeze(-2).repeat(1,size,1),self.rEmb[left[:,0]]),dim=2)-0.8) + (1-lefte)*self.relu(0.8-lefte)*self.relu(torch.sum(self.t_norm(righte.unsqueeze(-1).repeat(1, 1, size),self.rEmb[left[:,0]]),dim=1)-0.8)))

        return loss
        
        
        

    def forward(self, batch, atype, device):
        left, right, negf = batch
        
        loss, lefte, righte, b_c_mask, b_r_mask = None, None, None, None, None
        
        self.cEmb[-1,:].detach().masked_fill_(self.cEmb[-1,:].gt(0.0),1.0)
        self.cEmb[-2,:].detach().masked_fill_(self.cEmb[-2,:].lt(1),0.0)
        
        
        if atype == 0:
            lefte = self.neg(self.cEmb[left],-negf[:,0])
            righte = self.neg(self.cEmb[right],negf[:,1])
            shape = lefte.shape
            
        elif atype == 1:
            righte = self.neg(self.cEmb[right], negf[:,2])
            shape = righte.shape
            lefte = self.t_norm(self.neg(self.cEmb[left[:,0]],negf[:,0]), self.neg(self.cEmb[left[:,1]],negf[:,1]))

        elif atype == 2:
            lefte = self.neg(self.cEmb[left], negf[:,0])
            shape = lefte.shape
            righte = self.t_norm(self.neg(self.cEmb[right[:,0]],negf[:,1]), self.neg(self.cEmb[right[:,1]],negf[:,2]))

        elif atype == 3:
            lefte = self.neg(self.cEmb[left], negf[:,0])
            shape = lefte.shape
            righte = self.exist(self.rEmb[right[:,0]], self.neg(self.cEmb[right[:,1]],negf[:,1]))

        elif atype == 4:
            lefte = self.neg(self.cEmb[left], negf[:,0])
            shape = lefte.shape
            righte = self.forall(self.rEmb[right[:,0]],self.neg(self.cEmb[right[:,1]], negf[:,1]))
            
            
        elif atype == 5:
            righte = self.neg(self.cEmb[right], negf[:,1])
            shape = righte.shape
            lefte = self.exist(self.rEmb[left[:,0]],self.neg(self.cEmb[left[:,1]], negf[:,0]))

        elif atype == 6:
            righte = self.neg(self.cEmb[right], negf[:,1])
            shape = righte.shape
            lefte = self.forall(self.rEmb[left[:,0]],self.neg(self.cEmb[left[:,1]], negf[:,0]))

        if self.logic_name == "Rule":        
            loss = self.rule_based_loss(lefte, atype, righte, left, right, negf)
        elif self.logic_name == "Combined":
            loss = self.loss_weight*self.HierarchyLoss(lefte, righte) + (1-self.loss_weight)*self.rule_based_loss(lefte, atype, righte, left, right, negf)
        elif self.logic_name == "Hierarchy":
            loss = self.HierarchyLoss(lefte, righte)
        else:
            loss = self.HierarchyLoss(lefte, righte)
        

        return loss