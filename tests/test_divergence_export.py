"""Test tracked split isolation, automated zoom notes, and sequenced export names."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.parse import urlencode

import numpy as np
from pydantic import ValidationError

from pipeline.geometry import framing_boxes
from pipeline.media import ff, read, save, streams
from pipeline.planner import plan
from pipeline.qc import apply_tags, audit, validate_split_stack
from pipeline.render import export_filename, publish_export, suggest_export_filename
from pipeline.schemas import PlanEntry, plan_contract
from pipeline.split_framing import divergence, tracked_bounds
from pipeline.subjects import candidate_groups
from tests.studio_api_smoke import call, get, live, until
from tests.test_zoom import timeline
from tests.verify_v3 import packets

WORK = Path('work/test_15m')


def diverging_tracks():
    fps=30
    frames=100
    detections=[]
    for frame in range(0,frames,2):
        distance=np.interp(frame,[0,18,56,98],[.105,.105,.33,.33])
        for ident,side in enumerate((-1,1),1):
            detections.append(dict(frame=frame,sample=frame,id=ident,x=.5+side*distance,
                                   y=.61 if side<0 else .64,w=.07,h=.21,confidence=.9,
                                   class_id=0,score=.9))
    return dict(source='synthetic.mp4',first=0,frames=frames,fps=str(fps),audio=False,
                width=1920,height=1080,active_y=0,active_h=1080,crop_w=608,version=6,
                shots=[dict(start=0,end=frames-1,shot_id=0,objects=detections,proxy_samples=[0,frames])])


class IsolationTests(unittest.TestCase):
    def test_divergence_builds_a_verified_ground_level_split(self):
        tracks=diverging_tracks()
        proposed=plan(tracks)
        summary=audit(proposed,tracks)
        plan_contract(proposed)
        together,split=proposed['entries'][:2]
        self.assertEqual(together['mode'],'crop')
        self.assertIsNone(together.get('split_kind'))
        self.assertEqual(together['zoom'],1.)
        self.assertEqual(together['end']+1,split['start'])
        self.assertEqual(split['split_kind'],'same_shot')
        self.assertGreaterEqual(split['end']-split['start']+1,30)
        self.assertEqual(split['source'],'ai')
        self.assertTrue(split['needs_review'])
        self.assertEqual(summary['breakdown']['ZOOM_FRAMING'],1)
        note=split['editorial_decision']['review_prompt']
        for panel,key in zip(('Top A','Bottom B'),('top_box','bottom_box')):
            box=split[key]
            self.assertGreater(box['y'],.55)
            self.assertTrue(1.05<box['zoom']<=2.)
            self.assertIn(f'{panel} ({box["zoom"]:.2f}x, y=',note)
        frame_ids=np.arange(split['start'],split['end']+1)
        for panel,ident in enumerate((1,2)):
            samples,_=tracked_bounds(candidate_groups(tracks['shots'][0])['objects',ident],frame_ids,30)
            for frame,bounds in zip(frame_ids,samples):
                left,right=framing_boxes(proposed,split,int(frame))
                self.assertLessEqual(left[0]+left[2],right[0])
                own=(left,right)[panel]
                self.assertLessEqual(own[0],bounds[0]*proposed['width'])
                self.assertGreaterEqual(own[0]+own[2],bounds[2]*proposed['width'])
        overlap=deepcopy(split)
        overlap['bottom_box']=deepcopy(overlap['top_box'])
        with self.assertRaisesRegex(ValueError,'overlap'):
            validate_split_stack(overlap,proposed,shot=tracks['shots'][0])
        for camera in (overlap['top_box'],overlap['bottom_box']):
            camera.update(zoom=3.,keyframes=[])
        with self.assertRaises(ValidationError):
            PlanEntry.model_validate(overlap)
        overlap['source']='manual_ui'
        PlanEntry.model_validate(overlap)
        validate_split_stack(overlap,proposed,shot=tracks['shots'][0])
        apply_tags(overlap,split['qc_flags'])
        self.assertNotIn('ZOOM_FRAMING',overlap['qc_flags'])
        self.assertEqual(overlap['top_box']['zoom'],3.)

    def test_small_separation_transient_and_ots_never_create_automatic_splits(self):
        tracks=diverging_tracks()
        shot=tracks['shots'][0]
        for label,objects in (
            ('never diverging',[{**d,'x':.5+(d['x']-.5)*.45} for d in shot['objects']]),
            ('brief separation',[{**d,'x':.5+(d['x']-.5)*(.3 if d['frame']>=66 else 1.)} for d in shot['objects']]),
            ('OTS',shot['objects']),
        ):
            fixture={**shot,'objects':objects,'grammar':'OTS_LEFT_TO_RIGHT' if label=='OTS' else 'WIDE_ACTION'}
            with self.subTest(label=label):
                self.assertIsNone(divergence(fixture,candidate_groups(fixture),1920,1080,30))

    def test_nearby_named_prop_is_preserved_but_is_not_required(self):
        fixture=diverging_tracks()['shots'][0]
        fixture.update(grammar='WIDE_ACTION',direction={'narrative_object':'a suitcase'})
        people=fixture['objects']
        props=[{**d,'id':3,'class_id':28,'x':d['x']-.065,'y':d['y']+.035,'w':.04,'h':.09}
               for d in people if d['id']==1]
        for visible,expected in ((props,('objects',3)),(props[:10],None)):
            shot={**fixture,'objects':people+visible}
            beat=divergence(shot,candidate_groups(shot),1920,1080,30)
            self.assertIsNotNone(beat)
            self.assertEqual(beat.context,expected)

    def test_automatic_crop_zoom_in_static_or_keyframed_paths_gets_review(self):
        crop=dict(mode='crop',source='ai',zoom=1.05,x=.6,y=.58)
        apply_tags(crop,[])
        self.assertFalse(crop['needs_review'])
        crop.update(zoom=1.16)
        apply_tags(crop,[])
        self.assertEqual(crop['qc_flags'],['ZOOM_FRAMING'])
        self.assertTrue(crop['needs_review'])
        self.assertIn('1.16x, y=0.58',crop['editorial_decision']['framing_rationale'])
        crop.update(zoom=1.,interpolation='linear',keyframes=[dict(t_norm=0.,zoom=1.,x=.6,y=.5),
                                                             dict(t_norm=1.,zoom=1.27,x=.7,y=.59)])
        apply_tags(crop,crop['qc_flags'])
        self.assertIn('1.00–1.27x',crop['editorial_decision']['review_prompt'])
        self.assertEqual(crop['editorial_decision']['framing_rationale'].count('Auto-zoomed'),1)

    def test_windows_file_names(self):
        for raw,expected in [(' Picture.MP4. ','Picture.mp4'),('NUL.txt','_NUL.txt.mp4'),
                             ('COM¹','_COM¹.mp4'),('../cut: take?*','_cut_ take__.mp4'),
                             ('First\\Pass','First_Pass.mp4')]:
            self.assertEqual(export_filename(raw),expected)
        with self.assertRaises(ValueError):
            export_filename('...')
        long_input=Path('長'*190+'.mp4')
        name=suggest_export_filename(WORK,long_input,'lossless')
        self.assertTrue(name.endswith('_lossless_v01.mp4'))
        self.assertEqual(export_filename(name),name)

    def test_publish_refuses_a_file_created_after_export_started(self):
        with TemporaryDirectory(dir='work') as folder:
            source=Path(folder)/'rendered.mp4'
            output=Path(folder)/'previous.mp4'
            source.write_bytes(b'new')
            output.write_bytes(b'original')
            with self.assertRaisesRegex(FileExistsError,'already exists'):
                publish_export(source,output,False)
            self.assertEqual(output.read_bytes(),b'original')
            publish_export(source,output,True)
            self.assertEqual(output.read_bytes(),b'new')


def api_checks(path):
    fixture=read(path)
    with live(path,media=False) as base:
        def suggest(quality='high',filename=None):
            params={'quality':quality}
            if filename is not None:
                params['filename']=filename
            return get(base,'/api/export/suggest-name?'+urlencode(params))

        def start(filename,*,overwrite=False,expected=202):
            return json.loads(call(base,'/api/export/start','POST',{
                'quality':'high','filename':filename,'overwrite':overwrite},expected=expected)[1])

        def completed():
            status=get(base,'/api/export/status')
            assert status['state']!='failed',status
            return status if status['state']=='complete' else None

        for num in (1,2,3):
            suggestion=suggest()
            name=f'fixture_high_v{num:02d}.mp4'
            assert suggestion['filename']==suggestion['suggested']==name and not suggestion['exists'],suggestion
            if num<3:
                (path.parent/name).write_bytes(bytes([num]))
        for preset in ('mezzanine','lossless'):
            assert suggest(preset)['filename']==f'fixture_{preset}_v01.mp4'
        assert suggest(filename='FIXTURE_HIGH_V01.MP4')['exists']
        call(base,'/api/export/start','POST',{'filename':'fixture_high_v01','overwrite':'true'},expected=422)
        for wrong in ('fixture_high_v02.mp4','FIXTURE_HIGH_V01'):
            assert 'already exists' in start(wrong,expected=409)['detail']
        assert (path.parent/'fixture_high_v01.mp4').read_bytes()==b'\x01'
        assert (path.parent/'fixture_high_v02.mp4').read_bytes()==b'\x02'
        raw='Review: take?'
        fixed='Review_ take_.mp4'
        assert suggest(filename=raw)['filename']==fixed
        assert start(raw)['filename']==fixed
        exported=Path(until(completed,60)['output'])
        assert exported==path.parent.absolute()/fixed,exported
        video,audio=streams(exported)
        assert int(video['nb_frames'])==fixture['frames'] and video['avg_frame_rate']=='60/1'
        assert audio['codec_name']=='aac' and packets(exported)==packets(fixture['source'])[:len(packets(exported))]
        assert suggest(filename=fixed)['replaceable']
        start(raw,expected=409)
        # Confirm an overwrite replaces a previous file only after successful muxing.
        exported.write_bytes(b'previous export')
        start(raw,overwrite=True)
        assert Path(until(completed,60)['output'])==exported
        assert int(streams(exported)[0]['nb_frames'])==fixture['frames']
        with patch('studio.server.subprocess.Popen') as explorer:
            call(base,'/api/os/open-output','POST',{})
        explorer.assert_called_once_with(['explorer.exe','/select,',str(exported)])
        print(f'Export API verified three sequential names, preset isolation, and explicit overwrite of {fixed}.',flush=True)


def native_checks(path):
    from studio.launcher import launch

    def verify(window):
        js=window.evaluate_js
        def button(label):
            return js(f"""[...document.querySelectorAll('button')].find(e=>e.textContent.trim().startsWith({label!r}))?.click()""")
        def current_name(value):
            return js(f'document.querySelector(\'[aria-label="Output Filename"]\')?.value==={value!r}')
        def change_name(value):
            js(f"""(() => {{const input=document.querySelector('[aria-label="Output Filename"]');
                Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(input,{value!r});
                input.dispatchEvent(new InputEvent('input',{{bubbles:true}}));}})()""")
        until(lambda:js("!!document.querySelector('[data-studio-ready]')"),20)
        button('Zoom Framing')
        until(lambda:js("document.querySelector('.shot-card .zoom-framing')?.textContent==='Zoom Framing'"),6)
        button('Export')
        until(lambda:current_name('fixture_mezzanine_v01.mp4'),6)
        js("document.querySelector('input[name=quality][value=high]').click()")
        until(lambda:current_name('fixture_high_v02.mp4'),6)
        change_name('fixture_high_v01')
        until(lambda:js("document.querySelector('.export-conflict')?.textContent.includes('File already exists')"),6)
        assert js("document.querySelector('.drawer-actions .primary').disabled")
        js("document.querySelector('.export-conflict input').click()")
        assert js("!document.querySelector('.drawer-actions .primary').disabled")
        js("document.querySelector('input[name=quality][value=lossless]').click()")
        until(lambda:js("document.querySelector('.export-conflict button')?.textContent.includes('lossless_v01.mp4')"),6)
        assert current_name('fixture_high_v01')
        button('Next Version')
        until(lambda:current_name('fixture_lossless_v01.mp4'),6)
        button('Start Export')
        until(lambda:js("document.querySelector('.export-status p')?.textContent.endsWith('fixture_lossless_v01.mp4')"),60)
        assert (path.parent/'fixture_lossless_v01.mp4').is_file()
        assert js("[...document.querySelectorAll('button')].some(b=>b.textContent.includes('Reveal in Explorer')&&!b.disabled)")
        print('WebView2 verified Zoom Framing, name switching, collision confirmation, and a completed named export.',flush=True)

    # Seed an existing export and show a flagged automatic crop in the temporary project.
    (path.parent/'fixture_high_v01.mp4').write_bytes(b'previous export')
    fixture=read(path)
    crop=fixture['entries'][0]
    crop.update(source='ai',zoom=1.28)
    apply_tags(crop,[])
    save(path,fixture)
    launch(path,verify=verify)


def file_digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--native',action='store_true')
    args=parser.parse_args()
    saved=WORK/'reframe_plan.json'
    digest=file_digest(saved)
    try:
        with TemporaryDirectory(dir=WORK,ignore_cleanup_errors=True) as directory:
            folder=Path(directory)
            source=folder/'fixture.mp4'
            ff(['-loglevel','error','-f','lavfi','-i','testsrc2=size=640x360:rate=60:duration=1.5',
                '-f','lavfi','-i','sine=frequency=320:sample_rate=48000','-shortest','-c:a','aac',
                '-c:v','libx264','-pix_fmt','yuv420p',source])
            path=folder/'reframe_plan.json'
            save(path,timeline(source))
            (native_checks if args.native else api_checks)(path)
    finally:
        assert file_digest(saved)==digest,'The user timeline changed'
        print('Saved plan SHA-256',digest,flush=True)


if __name__=='__main__':
    main()
