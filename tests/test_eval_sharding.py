import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from common.eval_sharding import shard_indices,select_shard
from scripts.test_meld_multigpu import merge

class ShardingTests(unittest.TestCase):
    def test_complete_batch_preserving_split(self):
        for total in [19,2610]:
            pieces=[shard_indices(total,3,rank,8) for rank in range(3)]
            self.assertEqual(sorted(sum(pieces,[])),list(range(total)))
            for start in range(0,total,8):
                block=set(range(start,min(start+8,total)))
                self.assertEqual(sum(block.issubset(set(piece)) for piece in pieces),1)

    def test_metadata_alignment(self):
        with patch.dict(os.environ,{'MELD_EVAL_SHARD_COUNT':'3','MELD_EVAL_SHARD_RANK':'1'}):
            p,y,m=select_shard(list(range(19)),list(range(19)),[{'value':i} for i in range(19)],8)
        self.assertEqual(p,list(range(8,16)));self.assertEqual(p,y)
        self.assertEqual([r['Eval_Index'] for r in m],p)

    def test_merge_and_reject_duplicate(self):
        import pandas as pd
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)
            data=pd.DataFrame({'Dialogue_ID':[1,1,2],'Utterance_ID':[0,1,0],'Emotion':['joy','anger','neutral']})
            data.to_csv(path/'source.csv',index=False)
            rows=data.rename(columns={'Emotion':'True_Label'}).assign(Eval_Index=[0,1,2],Eval_Total=3,Pred_Label=['joy','anger','neutral'])
            rows.iloc[[2,0]].to_csv(path/'a.csv',index=False);rows.iloc[[1]].to_csv(path/'b.csv',index=False)
            result=merge([path/'a.csv',path/'b.csv'],path/'merged.csv',path/'source.csv')
            self.assertEqual(result['accuracy'],1)
            with self.assertRaises(ValueError):merge([path/'a.csv',path/'a.csv'],path/'bad.csv',path/'source.csv')

    def test_iemocap_merge(self):
        import pandas as pd
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)
            source=pd.DataFrame({'ID':['Ses05A','Ses05B'],'Emotion':['anger','joy']})
            source.to_csv(path/'source.csv',index=False)
            data=pd.DataFrame({'ID':['Ses05B','Ses05A'],'True_Label':['joy','anger'],
                               'Pred_Label':['joy','anger'],'Eval_Index':[1,0],'Eval_Total':[2,2]})
            data.to_csv(path/'shard.csv',index=False)
            result=merge([path/'shard.csv'],path/'merged.csv',path/'source.csv','iemocap')
            self.assertEqual(result['accuracy'],1)
            self.assertEqual(pd.read_csv(path/'merged.csv').ID.tolist(),['Ses05A','Ses05B'])

if __name__=='__main__':unittest.main()
