import numpy as np
import torch

from torch.utils.data import DataLoader
from torch.utils.data.sampler import RandomSampler
from Dataset import OntologyDataset

import pickle
import csv
from model import DFALC
from Evaluation import MaskABox

import os
import click as ck
@ck.command()
@ck.option(
    '--info_path', default="input/", help='')
@ck.option(
    '--out_path', default="new_output/", help='')
@ck.option(
    '--save_path', default="new_output/", help='')
@ck.option(
    '--iter_path', default="ontologies/", help='')
@ck.option(
    '--mask_rate', default=0.0, help='')
@ck.option(
    '--alpha', default=0.8, help='')
@ck.option(
    '--learning_rate', default=2e-4, help='')
@ck.option(
    '--epoch_size', default=50000, help='')
@ck.option(
    '--batch_size', default=64, help='')
@ck.option(
    '--earlystopping', default=10, help='100 epochs as a unit')
@ck.option(
    '--train', default=True, help='')
@ck.option(
    '--model_name', default="Godel", help='')
@ck.option(
    '--device_name', default="cpu", help='')
@ck.option(
    '--loss_weight', default=0.5, help='')
@ck.option(
    '--tnorm', default="godel", help='T-norm type: godel, product, lukas, yager, hamacher')
@ck.option(
    '--implication', default="R", help='Implication type: R (Residual) or S (Standard)')
@ck.option(
    '--lambda_hamacher', default=0.5, help='Lambda parameter for Hamacher T-norm (λ ≥ 0)')
@ck.option(
    '--p_yager', default=2.0, help='P parameter for Yager T-norm (p > 0)')
@ck.option(
    '--s_sigmoidal', default=1.0, help='S parameter for Sigmoidal implication (steepness parameter)')
@ck.option(
    '--b0_sigmoidal', default=0.0, help='B0 parameter for Sigmoidal implication (bias parameter)')
@ck.option(
    '--base_implication', default="kleene_dienes", help='Base implication for Sigmoidal: kleene_dienes, lukasiewicz, godel, reichenbach, yager')

def main(info_path, out_path, save_path, iter_path, mask_rate, alpha, learning_rate, epoch_size, batch_size, earlystopping, train, model_name, device_name, loss_weight, tnorm, implication, lambda_hamacher, p_yager, s_sigmoidal, b0_sigmoidal, base_implication):
    logs = [("step","loss")]
    device = torch.device(device_name)

    if train:
        out_path = os.path.join(out_path,"mask_" + str(mask_rate)+"/")
        save_path = os.path.join(save_path,"mask_" + str(mask_rate)+"/")
        if not os.path.exists(out_path):
            os.mkdir(out_path)
        
            
        for file_idx, file_name in enumerate(os.listdir(iter_path)):
            print(file_name)
            if os.path.exists(os.path.join(out_path,file_name+".cEmb.pkl")):
                continue
            
            params = {
                "conceptPath": os.path.join(info_path,file_name+"_concepts.txt"),
                "allconceptPath": os.path.join(info_path,file_name+"_class.txt"),
                "rolePath": os.path.join(info_path,file_name+"_roles.txt"),
                "individualPath": os.path.join(info_path,file_name+"_individuals.txt"),
                "normalizationPath": os.path.join(info_path,file_name+"_normalization.txt"),
                "annotationPath": os.path.join(info_path,file_name+"_annotation.txt"),
                "aboxPath":os.path.join(info_path,file_name+"_abox.txt"),
                "batchSize": batch_size,
                "epochSize": epoch_size,
                "earlystopping": earlystopping,

            }

            data = OntologyDataset(params,save_path+file_name)
            
            eva = MaskABox(params["aboxPath"], data.concept2id, data.role2id, data.individual2id,alpha=alpha,mask_rate=mask_rate,save_path=save_path+file_name)
            eva_log = open(out_path+file_name+".evaluation.txt","w")
            eva_log.write("Initial masked cEmb MSE loss: {}\n".format(eva.MSE(eva.true_cEmb,eva.masked_cEmb)))
            eva_log.write("Initial masked rEmb MSE loss: {}\n".format(eva.MSE(eva.true_rEmb,eva.masked_rEmb)))
            print("Initial masked cEmb MSE loss: {}\n".format(eva.MSE(eva.true_cEmb,eva.masked_cEmb)))
            print("Initial masked rEmb MSE loss: {}\n".format(eva.MSE(eva.true_rEmb,eva.masked_rEmb)))

            # auto loss_weight calculate 
            class_counts = []
            for mode in range (7):
                data.mode = mode
                class_counts.append(len(data))
            
            loss_weight = (class_counts[0] + class_counts[1] + class_counts[2]) / sum(class_counts)
            loss_weight = 0.5
            print("loss_weight: ", loss_weight)
            print("tnorm: ", tnorm)
            print("implication: ", implication)
            print("lambda_hamacher: ", lambda_hamacher)
            print("p_yager: ", p_yager)
            print("s_sigmoidal: ", s_sigmoidal)
            print("b0_sigmoidal: ", b0_sigmoidal)
            print("base_implication: ", base_implication)
            model = DFALC(params, data.conceptSize, data.roleSize, eva.masked_cEmb, eva.masked_rEmb, device, 
                        loss_weight=loss_weight, name=model_name, tnorm=tnorm, implication=implication, 
                        lambda_hamacher=lambda_hamacher, p_yager=p_yager).to(device)

            optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

            for mode in range(7):
                data.mode = mode
                print(mode, len(data))
                
            nepoch =0
            best_loss = 1e9
            for nepoch in range(int(params["epochSize"])):
                stable_iter = 0
                tr_loss, nb_tr_steps = 0,0
                losses = []
                
                for mode in range(7):
                    data.mode = mode
                    if len(data) == 0: continue
                    train_dataloader = DataLoader(data, sampler = RandomSampler(data), batch_size = params["batchSize"])
                
                    for bid, batch in enumerate(train_dataloader):
                        ptriplets = [b.to(device) for b in batch]
                        loss = model(ptriplets, mode, device)
                        losses.append(loss)
                            
                loss = losses[0]
                for i in range(1,len(losses)):
                    loss += losses[i]

                optimizer.zero_grad()
                loss.backward(retain_graph=True)
                tr_loss += loss.item()
                nb_tr_steps += 1

                optimizer.step()

                logs.append((nepoch,tr_loss/nb_tr_steps))

                if nepoch % 100==0:
                    print(nepoch, tr_loss/nb_tr_steps)
               
                    if best_loss>tr_loss/nb_tr_steps:
                        best_loss = tr_loss/nb_tr_steps
                        n_stop = 0
                    else:
                        n_stop += 1
                    if n_stop >= params["earlystopping"]:
                        break

            pickle.dump(model.cEmb.cpu().detach().numpy(),open(os.path.join(out_path,file_name+".cEmb.pkl"),"wb"))
            pickle.dump(model.rEmb.cpu().detach().numpy(),open(os.path.join(out_path,file_name+".rEmb.pkl"),"wb"))

            

            with open(os.path.join(out_path,file_name+'_losses.csv'), 'w') as f:
                writer= csv.writer(f)
                writer.writerows(logs)

            print("After training: ", eva.MSE(eva.true_cEmb,model.cEmb.cpu().detach().numpy()))
            print("After training: ", eva.MSE(eva.true_rEmb,model.rEmb.cpu().detach().numpy()))
            eva_log.write("loss: {}\n".format(tr_loss/nb_tr_steps))
            eva_log.write("After training: {}\n".format(eva.MSE(eva.true_cEmb,model.cEmb.cpu().detach().numpy())))
            eva_log.write("After training: {}\n".format(eva.MSE(eva.true_rEmb,model.rEmb.cpu().detach().numpy())))
            eva_log.write("ontology data:{}\n".format(class_counts))
            eva_log.write("loss_weight: {}\n".format(loss_weight))
            eva_log.flush()
            eva_log.close()
    
if __name__ == "__main__":
    main()