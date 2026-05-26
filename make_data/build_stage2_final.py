import json
fchembl='../sme_data/stage2_chembl_opt_train.json'
fsme='../sme_data/stage2_pmo_sme_opt_train.json'
dchembl=json.load(open(fchembl))
dsme=json.load(open(fsme))
print(len(dchembl),len(dsme))
json.dump(dchembl+2*dsme,open('../sme_data/stage2_fianl_train.json','w'))