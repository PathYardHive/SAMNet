"""Extract externally annotated cells on target panel genes, never reading target labels."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
from pathlib import Path
import pandas as pd,numpy as np,anndata as ad,scanpy as sc,gzip,tarfile,json,sys,re
from scipy.sparse import issparse
import argparse
P=Path(__file__).resolve().parent
ROOT=P.parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("reference",choices=("brain","pancreas","kidney","melanoma","breast","lung"))
parser.add_argument("--counts-dir",type=Path,default=ROOT/"output/external_counts")
parser.add_argument("--raw-reference-dir",type=Path,required=True)
parser.add_argument("--output",type=Path,default=ROOT/"local_reference_data/panel_refs")
args=parser.parse_args()
O,R,D=args.counts_dir,args.raw_reference_dir,args.output
D.mkdir(parents=True,exist_ok=True)
def save(name,ds,x,genes,labels,groups,raw_labels,ids):
 np.savez_compressed(D/f'{ds}_{name}.npz',expression=np.asarray(x,dtype=np.float32),genes=np.array(genes,dtype=str),labels=np.array(labels,dtype=str),groups=np.array(groups,dtype=str),raw_labels=np.array(raw_labels,dtype=str),cell_ids=np.array(ids,dtype=str))
 print('SAVED',ds,name,np.shape(x),pd.Series(labels).value_counts().to_dict(),flush=True)
def panel(ds):return ad.read_h5ad(O/f'{ds}_raw_counts.h5ad',backed='r').var_names.tolist()
which=args.reference
if which=='brain':
 soft=gzip.open(R/'GSE67835_family.soft.gz','rt').read();meta={}
 for s in soft.split('^SAMPLE = ')[1:]:
  gsm=s.splitlines()[0].strip();chars={}
  for line in s.splitlines():
   if line.startswith('!Sample_characteristics_ch1 = '):
    k,v=line.split(' = ',1)[1].split(': ',1);chars[k]=v
  meta[gsm]=chars
 bm={'OPC':'OPC_program','astrocytes':'Astroglial_program','endothelial':'Endothelial','microglia':'Myeloid','neurons':'Neuronal_program','oligodendrocytes':'Oligodendroglial_program'}
 union=set(panel('Brain_Alzheimers'))|set(panel('Brain_Glioblastoma'));expr=[];labels=[];groups=[];raw=[];ids=[]
 with tarfile.open(R/'GSE67835_RAW.tar') as t:
  for member in t.getmembers():
   gsm=member.name.split('_')[0];m=meta[gsm]
   if not m.get('age','').startswith('postnatal') or m.get('cell type') not in bm:continue
   with gzip.open(t.extractfile(member),'rt') as f:
    vals={}
    for line in f:
     g,v=line.strip().split();
     if g in union:vals[g]=float(v)
   expr.append(vals);labels.append(bm[m['cell type']]);groups.append(m['experiment_sample_name']);raw.append(m['cell type']);ids.append(gsm)
 genes=sorted(set(g for d in expr for g in d));frame=pd.DataFrame(expr).reindex(columns=genes,fill_value=0).fillna(0)
 for ds in ['Brain_Alzheimers','Brain_Glioblastoma']:
  gs=[g for g in panel(ds) if g in frame];save('GSE67835',ds,frame[gs].to_numpy(),gs,labels,groups,raw,ids)
 pd.DataFrame.from_dict(meta,orient='index').to_csv(D/'GSE67835_metadata.csv')
elif which=='pancreas':
 gs=panel('Pancreas');frames=[]
 with tarfile.open(R/'GSE84133_RAW.tar') as t:
  for member in t.getmembers():
   if 'human' not in member.name:continue
   with gzip.open(t.extractfile(member),'rt') as f:d=pd.read_csv(f,usecols=lambda c:c in gs or c in ['barcode','assigned_cluster'])
   d['reference_group']=re.search(r'human\d',member.name).group();frames.append(d)
 df=pd.concat(frames,ignore_index=True);print(df.columns[:8].tolist(),flush=True)
 mp={'alpha':'Epithelial','beta':'Epithelial','delta':'Epithelial','gamma':'Epithelial','epsilon':'Epithelial','acinar':'Epithelial','ductal':'Epithelial','activated_stellate':'Mesenchymal','quiescent_stellate':'Mesenchymal','endothelial':'Endothelial','macrophage':'Immune','mast':'Immune','t_cell':'Immune','schwann':'Schwann_program'}
 assert set(df.assigned_cluster)<=set(mp)
 found=[g for g in gs if g in df];save('GSE84133','Pancreas',df[found].fillna(0).to_numpy(),found,df.assigned_cluster.map(mp),df.reference_group,df.assigned_cluster,df.barcode)
elif which=='kidney':
 df=pd.read_csv(R/'GSE159115_normal_anno.csv.gz');frames=[];lab=[];groups=[];raw=[];ids=[];gs=panel('Kidney')
 mp={g:'Epithelial' for g in ['PC','CNT','DCT','TAL','IC-A','PT-C','IC-B','PT-B','tAL','IC-PC','DL','UC','PT-A','Podo']};mp.update({g:'Endothelial' for g in ['AVR','AEA-DVR','GC']});mp.update({g:'Mesenchymal' for g in ['vSMC','Peri','Mesangial']});mp.update({g:'Immune' for g in ['Macro','Mono','NKcell','Tcell','Bcell']})
 for sample in sorted(df['sample'].unique()):
  a=sc.read_10x_h5(next(R.glob(f'*_{sample}_filtered_gene_bc_matrices_h5.h5')));a.var_names_make_unique();a.obs_names=sample+'_'+a.obs_names
  m=df[(df['sample']==sample)&df.anno.isin(mp)].copy();assert set(m.cell)<=set(a.obs_names)
  available=[g for g in gs if g in a.var_names]
  if not frames:
   print('KIDNEY MISSING GENES',sorted(set(gs)-set(available)),flush=True);gs=available
  assert available==gs,'Reference samples differ in available gene annotation'
  x=a[m.cell.tolist(),gs].X;frames.append(x.toarray());lab.extend(m.anno.map(mp));groups.extend(m.patient);raw.extend(m.anno);ids.extend(m.cell)
 save('GSE159115_normal','Kidney',np.vstack(frames),gs,lab,groups,raw,ids)
elif which=='melanoma':
 gs=panel('Skin');found=[];vectors=[]
 with gzip.open(R/'GSE72056_melanoma.txt.gz','rt') as f:
  ids=f.readline().strip().split('\t')[1:];groups=f.readline().strip().split('\t')[1:];mal=np.array(f.readline().strip().split('\t')[1:],int);typ=np.array(f.readline().strip().split('\t')[1:],int)
  for line in f:
   g,values=line.rstrip().split('\t',1)
   if g in gs:found.append(g);vectors.append(np.fromstring(values,sep='\t',dtype=np.float32))
 mp={1:'T_NK',2:'B_lineage',3:'Myeloid',4:'Endothelial',5:'Mesenchymal',6:'T_NK'};label=np.array(['Melanocytic_program' if m==2 else mp.get(c,'Unknown') if m==1 else 'Unknown' for m,c in zip(mal,typ)]);keep=label!='Unknown'
 # Published log2(TPM/10+1), inverted to a common abundance scale before panel normalization.
 x=np.maximum(np.exp2(np.stack(vectors).T)-1,0)
 save('GSE72056','Skin',x[keep],found,label[keep],np.array(groups)[keep],np.array(['malignant' if m==2 else str(c) for m,c in zip(mal,typ)])[keep],np.array(ids)[keep])
elif which=='breast':
 from scipy.io import mmread
 gs=panel('Breast_Sample2');frames=[];meta=[]
 # Six smallest GEO sample files, selected solely on public file size before
 # target scoring; source cohort is 26 tumors, this reference uses six.
 selected=['CID4461','CID3946','CID3941','CID4465','CID3948','CID4463']
 for sample in selected:
  with tarfile.open(next(R.glob(f'GSM*_{sample}.tar.gz'))) as t:
   m=pd.read_csv(t.extractfile(f'{sample}/metadata.csv'));ids=pd.read_csv(t.extractfile(f'{sample}/count_matrix_barcodes.tsv'),header=None)[0].astype(str)
   genes=pd.read_csv(t.extractfile(f'{sample}/count_matrix_genes.tsv'),header=None)[0].astype(str);x=mmread(t.extractfile(f'{sample}/count_matrix_sparse.mtx')).T.tocsr()
  assert ids.tolist()==m.iloc[:,0].tolist()
  common=[g for g in gs if g in set(genes)]
  if not frames:gs=common
  assert gs==common
  gi=pd.Index(genes).get_indexer(gs);frames.append(x[:,gi].toarray());meta.append(m)
 df=pd.concat(meta,ignore_index=True);mp={'Cancer Epithelial':'Epithelial','Normal Epithelial':'Epithelial','Epithelial':'Epithelial','CAFs':'Mesenchymal','PVL':'Mesenchymal','Endothelial':'Endothelial','T-cells':'T_NK','Myeloid':'Myeloid','B-cells':'B_lineage','Plasmablasts':'B_lineage'}
 print('BREAST MAJOR TYPES',df.celltype_major.value_counts().to_dict(),flush=True);assert set(df.celltype_major)<=set(mp)
 lab=df.celltype_major.map(mp).to_numpy();is_mast=df.celltype_minor.str.contains('mast',case=False,na=False)|df.celltype_subset.str.contains('mast',case=False,na=False);lab[is_mast]='Mast'
 save('GSE176078_6donors','Breast_Sample2',np.vstack(frames),gs,lab,df['orig.ident'],df.celltype_major,df.iloc[:,0])
 df.to_csv(D/'GSE176078_selected_metadata.csv.gz',index=False)
elif which=='lung':
 df=pd.read_csv(R/'GSE131907_annotations.txt.gz',sep='\t');mp={'T/NK cells':'T_NK','Myeloid cells':'Myeloid','Epithelial cells':'Epithelial','B lymphocytes':'B_lineage','Fibroblasts':'Mesenchymal','MAST cells':'Mast','Endothelial cells':'Endothelial'}
 df=df[df.Sample_Origin.isin(['nLung','tLung'])&df['Cell_type.refined'].isin(mp)].copy();df['Cell_type']=df['Cell_type.refined']
 # Balanced reference subset is fixed without consulting target labels or predictions.
 df=df.groupby(['Sample','Cell_type'],group_keys=False).sample(frac=1,random_state=20261208).groupby(['Sample','Cell_type'],group_keys=False).head(100).reset_index(drop=True)
 union=set(panel('Lung'))|set(panel('MERFISH_Lung'));found=[];vec=[]
 with gzip.open(R/'GSE131907_raw_UMI.txt.gz','rt') as f:
  header=f.readline().strip().replace('"','').split('\t');print('LUNG HEADER',header[:3],len(header),flush=True)
  # Header may start with an empty gene-name cell or only contain cell names.
  cells=header[1:] if header[0] not in set(df.Index) and header[0] in ['', 'Index','Gene','gene'] else header
  ci=pd.Index(cells).get_indexer(df.Index);assert (ci>=0).all(),(df.Index[ci<0].head().tolist(),cells[:2])
  for i,line in enumerate(f):
   g,values=line.rstrip().split('\t',1);g=g.strip('"')
   if g in union:found.append(g);vals=np.fromstring(values,sep='\t',dtype=np.float32);assert len(vals)==len(cells);vec.append(vals[ci])
   if i%5000==0:print('LUNG REFERENCE ROW',i,'selected',len(found),flush=True)
 frame=pd.DataFrame(np.stack(vec).T,columns=found)
 df['reference_patient']=df.Sample.str.extract(r'(\d+)$',expand=False)
 assert df.reference_patient.notna().all()
 df.to_csv(D/'GSE131907_selected_metadata.csv.gz',index=False)
 for ds in ['Lung','MERFISH_Lung']:
  gs=[g for g in panel(ds) if g in frame];save('GSE131907',ds,frame[gs].to_numpy(),gs,df.Cell_type.map(mp),df.reference_patient,df.Cell_type,df.Index)
else:raise ValueError(which)
