"""Short, native-wire-checked argument examples for the B-Struct-v2 office menu."""
import json

# These are generic examples, independent of task IDs, instructions and outcomes.
EXAMPLES = {
    'calc_fill_column': dict(sheet='Sheet1', column='B', first_row=2, last_row=5, formula_template='=A{r}*2'),
    'calc_fill_row': dict(sheet='Sheet1', row=2, first_col='A', last_col='C', formula_template='={c}1*2'),
    'calc_fill_blanks': dict(sheet='Sheet1', range_ref='A2:A5', source='above'),
    'calc_set_cell': dict(sheet='Sheet1', a1_ref='A1', value='Title'),
    'calc_set_range': dict(sheet='Sheet1', start_a1='A1', values=[['Title', 1]]),
    'calc_split_text': dict(sheet='Sheet1', src_col='A', first_row=2, last_row=5, out_cols=['B','C'], delimiter=' '),
    'calc_new_sheet': dict(name='Summary'),
    'calc_rename_sheet': dict(current_name='Sheet1', new_name='Data'),
    'calc_pivot_table': dict(source_sheet='Data', source_range='A1:B9', dest_sheet='Summary',
                             row_fields=['Item'], data_fields=[['Amount','SUM']]),
    'calc_sort_range': dict(sheet='Sheet1', range_ref='A1:B9', sort_columns=[[0,True]]),
    'calc_freeze': dict(n_rows=1),
    'calc_format_number': dict(sheet='Sheet1', range_ref='A2:A9', format_string='0.00'),
    'calc_duplicate_range': dict(source_sheet='Data', source_range='A1:B9', dest_sheet='Summary', dest_anchor='A1'),
    'calc_copy_to_clipboard': dict(sheet='Sheet1', range_ref='A1:B9'),
    'calc_hide_range': dict(sheet='Sheet1', rows=[2]),
    'calc_insert_chart': dict(sheet='Sheet1', data_range='A1:B9'),
    'calc_export_file': dict(path='summary.pdf'),
    'calc_set_color': dict(sheet='Sheet1', range_ref='A1', bold=True),
    'calc_merge_cells': dict(sheet='Sheet1', range_ref='A1:B1'),
    'calc_data_validation': dict(sheet='Sheet1', range_ref='A2:A5', allowed_values=['Yes','No']),
    'calc_reorder_columns': dict(sheet='Sheet1', new_order=['B','A']),
    'calc_delete_columns': dict(sheet='Sheet1', cols=['B']),
    'calc_delete_rows': dict(sheet='Sheet1', rows=[2]),
    'writer_paste_at': dict(paragraph_index=0),
    'writer_line_spacing': dict(multiplier=1.5),
    'writer_font_size': dict(size=12),
    'writer_set_font': dict(font_name='Liberation Serif'),
    'writer_default_font': dict(font_name='Liberation Serif'),
    'writer_alignment': dict(alignment='center'),
    'writer_case_conversion': dict(mode='upper'),
    'writer_strikethrough': dict(target_indices=[0]),
    'writer_insert_page_break': dict(after_paragraph_index=0),
    'writer_page_numbers': dict(position='bottom_center'),
    'writer_capitalize_words': dict(target_indices=[0]),
    'writer_remove_highlighting': dict(target_indices=[0]),
    'writer_subscript_text': dict(pattern='2'),
    'writer_insert_table': dict(rows=2, cols=2),
    'writer_delete_table': dict(table_index=1),
    'writer_export_pdf': dict(output_filename='summary.pdf'),
    'writer_tabstops_split_align': dict(n_words_before_tab=3),
    'writer_set_color': dict(color='#225588'),
    'writer_find_replace': dict(mode='regex', pattern='old', replacement='new'),
    'writer_insert_image': dict(image_path='picture.png'),
    'writer_insert_paragraph_breaks': dict(target_idx=0),
    'writer_text_to_table': dict(start_index=0, end_index=2, separator=','),
    'writer_cross_reference': dict(citation_text='Reference', marker='[1]'),
    'impress_set_text': dict(slide=1, placeholder='title', text='Title'),
    'impress_set_font': dict(slide=1, placeholder='title', bold=True),
    'impress_set_paragraph': dict(slide=1, placeholder='title', alignment='center'),
    'impress_set_text_color': dict(slide=1, placeholder='title', color='#225588'),
    'impress_delete_shape': dict(slide=1, shape='Rectangle 1'),
    'impress_move_shape': dict(slide=1, shape='Rectangle 1', x='2cm', y='3cm'),
    'impress_set_shape_size': dict(slide=1, shape='Rectangle 1', width='3cm', height='2cm'),
    'impress_new_slide': dict(position='end', layout='blank'),
    'impress_delete_slide': dict(slide=2),
    'impress_duplicate_slide': dict(slide=1),
    'impress_move_slide': dict(slide=2, to=1),
    'impress_set_slide_orientation': dict(orientation='portrait'),
    'impress_set_slide_size': dict(width='25.4cm', height='19.05cm'),
    'impress_set_notes': dict(slide=1, text='Notes'),
    'impress_set_transition': dict(slide=1, transition_type='fade'),
    'impress_set_background': dict(slide=1, color='#225588'),
    'impress_insert_shape': dict(slide=1, preset='textbox', text='Title'),
    'impress_insert_image': dict(slide=1, image_path='picture.png'),
    'impress_insert_media': dict(slide=1, media_path='clip.mp3'),
    'impress_insert_chart': dict(slide=1, categories=['A','B'], values=[[1,2]]),
    'impress_insert_table': dict(slide=1, rows=2, cols=2),
    'impress_set_master_color': dict(role='title', color='#225588'),
    'impress_set_app_setting': dict(key='auto_save_interval', value=10),
    'impress_export_file': dict(path='slides.pdf', format='pdf'),
}


def menu(tools, domain):
    family = domain.removeprefix('libreoffice_')
    families = [family] if family in tools.FAMILIES else list(tools.FAMILIES) if domain == 'multi_apps' else []
    lines = []
    for family in families:
        native = tools.family_source(family)
        for name in sorted(native._WIRE_HANDLERS):
            example = EXAMPLES[name]
            if not native.step_to_wire(dict(example, action=name)):
                raise ValueError('Office menu example differs from the native signature: ' + name)
            lines.append(name + ' ' + json.dumps(example, separators=(',', ':')))
    return lines
